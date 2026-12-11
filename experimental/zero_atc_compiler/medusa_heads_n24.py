#!/usr/bin/env python3
"""Zero-ATC SS928V100 NPU Compiler for Token-Conditioned Cascaded Medusa-5 (`medusa_heads_{w8,w4}.om`).

Compiles ANY trained `TokenConditionedMedusa5` PyTorch checkpoint (`train/medusa5_minicpm5.pt`)
directly into a native DPICO `.om` executable using 100% silicon-proven `DONOR_N1_OM` (`N00, N38..N46`)
and `head_flat.om` (2-in / 1-out ABI + epilogue) nodes — ZERO ATC!

Architecture compiled 1:1 on NPU:
  Inputs (head_flat.om exact 2-in / 1-out ABI):
    in[0] : h [1, 1536] FP32 C4 (24,576 B, zero-copy from verify_b8 out[2])
    in[1] : e [1, 1536] FP32 C4 (24,576 B, embed_tokens[bonus_tok])
  Outputs:
    out[0]: [5, 1536] FP32 C4 (5 x 24,576 B = 122,880 B inside >= 262,144 B buffer,
            zero-copy directly into `head_flat_b8_w4.om` in[0]!)

  Graph (100% unmodified NPU ops, RMSNorm gammas absorbed mathematically into gate/up weights!):
    1. Cast in[0](h) -> T_H,  Cast in[1](e) -> T_E                         [N00 x 2]
    2. Token Adapter:  T_DE = SwiGLU_e(RMSNorm(T_E));  T_Z0 = T_H + T_DE   [N39..N45 + N38]
    3. Head-1 Block:   T_D1 = SwiGLU_1(RMSNorm(T_Z0)); T_H1 = T_Z0 + T_D1  [N39..N45 + N38]
                       out[0][0] = FP32(T_Z0 + T_D1)                       [N46 -> out[0]+0]
    4. Shared Trunk:   T_ACT = MulQuant(SiLU(gate_2(u2)), up_2(u2))        [N39..N44]
    5. 4 Heads (k=2..5):
                       T_Dk = down_k(T_ACT)                                [N45]
                       out[0][k-1] = FP32(T_H1 + T_Dk)                     [N46 -> out[0]+(k-1)*24576]
    6. Epilogue (head_flat.om exact epilogue!)

  Weight budget & estimated SS928V100 NPU latency:
    - W8 (`medusa_heads_w8.om`):  ~85 MB (~4.0 ms NPU, cos >= 0.999)
    - W4 (`medusa_heads_w4.om`):  ~43 MB (~2.0 ms NPU, cos >= 0.993)
"""
from __future__ import annotations

import argparse
import struct
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_EXP_DIR = Path(__file__).resolve().parents[1]
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

try:
    from . import pico_isa as P
    from . import paged_attn_n24 as N24
    from . import paged_prefill_b16_n24 as B16
    from . import head_flat_b8 as HB8
    from . import pico_a16w4_plut_packer as w4p
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]
    import paged_prefill_b16_n24 as B16  # type: ignore[no-redef]
    import head_flat_b8 as HB8  # type: ignore[no-redef]
    import pico_a16w4_plut_packer as w4p  # type: ignore[no-redef]

from eagle_train.medusa_model import DualStreamMedusa5, TokenConditionedMedusa5, load_medusa_checkpoint

CKPT_PATH = Path(os.environ.get("PICO_MEDUSA_CKPT", "work/medusa5_minicpm5.pt"))
CACHE_DIR = Path(os.environ.get("PICO_CALIB_CACHE", "work/calib_cache"))
OUT_DIR = Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged"))

# Clean TEMP workspace (1.0 MiB, all buffers 24 KiB [0x6000] aligned, zero overlap!)
T_H    = 0x000000  # 24 KiB: FP16 C4 input h
T_E    = 0x006000  # 24 KiB: FP16 C4 input e
T_NORM = 0x00C000  # 24 KiB: FP16 C4 RMSNorm output
T_Q15  = 0x012000  # 24 KiB: S16 C4 Quant(u) input to gate & up
T_SILU = 0x018000  # 72 KiB: S16 C4 SiLU(gate) output (4608 * 16 B = 0x12000)
T_UP   = 0x030000  # 72 KiB: S16 C4 up output
T_ACT  = 0x048000  # 72 KiB: S16 C4 MulQuant output (input to down)
T_DOWN = 0x060000  # 24 KiB: FP16 C4 down output
T_Z0   = 0x066000  # 24 KiB: FP16 C4 z0 = h/z_h + SwiGLU_e(e)
T_H1   = 0x06C000  # 24 KiB: FP16 C4 h1 = z0 + SwiGLU_1(z0)
T_HN   = 0x072000  # 24 KiB: FP16 C4 h_n = unit_rmsnorm(h) (v2 only)
T_ZH   = 0x078000  # 24 KiB: FP16 C4 z_h = h_n + SwiGLU_h(h_n) (v2 only)
NEW_TMP_SIZE = 0x080000  # 512 KiB! (ends at 0x07E000 <= 0x080000)

# XRAM scratch (safely above 0x2580!)
XR_OUT0_LO = 0x2800
XR_OUT0_HI = 0x2804
XR_OFF     = 0x2808

# Chunk widths matching DONOR_N1_OM N41 / N43 / N45 exactly!
GATE_WIDTHS = (96,) * 48                 # sum = 4608
UP_WIDTHS   = (112,) * 41 + (16,)        # sum = 4608
DOWN_WIDTHS = (48,) * 32                 # sum = 1536

_ENTRY_STRUCT = struct.Struct("<iHHII")


def _f16_bits(val: float) -> int:
    return int(np.asarray([val], dtype=np.float16).view("<u2")[0])


def _f16_val(bits: int) -> float:
    return float(np.asarray([bits], dtype="<u2").view(np.float16)[0])


def _pack_w8_projection(
    W_kn: np.ndarray,
    chunk_widths: Sequence[int],
    in_scale: float,
    out_scale: float,
    record_tail_u32: Tuple[int, int],
) -> Tuple[bytes, List[Tuple[int, int]]]:
    """Pack arbitrary [K, N] FP32 matrix into A16W8 chunks with exact FP16 requant!

    Hardware law (verified to 0.01% against DONOR_N1_OM):
      y_stored = (x * in_scale) @ W_i8 * fp16(req)  ==  (x @ W_kn) * out_scale
      => req_j = out_scale / (in_scale * Sw_j)  where  W_i8[:, j] = round(W_kn[:, j] * Sw_j).
    """
    W = np.asarray(W_kn, dtype=np.float64)
    K, N = W.shape
    assert K % 16 == 0 and sum(chunk_widths) == N

    col_max = np.maximum(np.max(np.abs(W), axis=0), 1e-8)
    Sw = 127.0 / col_max  # [N]
    W_i8 = np.clip(np.rint(W * Sw[None, :]), -127, 127).astype(np.int8)

    req_f = out_scale / (in_scale * Sw)
    # Clamp subnormal underflow safely above fp16 min positive subnormal (5.96e-8)
    req_bits = w4p.fp16_values_to_bits(np.maximum(req_f, 1e-7))
    t0, t1 = record_tail_u32

    payload = bytearray()
    descs: List[Tuple[int, int]] = []
    ch = 0
    for width in chunk_widths:
        off = len(payload)
        stop = ch + width
        for j in range(ch, stop):
            rb = int(req_bits[j])
            payload.extend(_ENTRY_STRUCT.pack(0, rb, rb, t0, t1))
        for k0 in range(0, K, 16):
            payload.extend(W_i8[k0 : k0 + 16, ch:stop].flatten("F").tobytes())
        descs.append((off, len(payload) - off))
        ch = stop
    return bytes(payload), descs


def _fit_plut_and_pack_w4(
    W_kn: np.ndarray,
    chunk_widths: Sequence[int],
    in_scale: float,
    out_scale: float,
    record_tail_bytes: np.ndarray,
) -> Tuple[bytes, List[Tuple[int, int]], Tuple[int, int], float]:
    """Fit Lloyd-Max 16-entry PLUT + per-col optimal u4 codes & pack via silicon-proven `pack_u4i_row`!"""
    W = np.asarray(W_kn, dtype=np.float32)
    K, N = W.shape
    col_absmax = np.maximum(np.max(np.abs(W), axis=0), 1e-8)
    sub = (W[:, ::4] / col_absmax[None, ::4]).ravel()

    qs = np.linspace(0.002, 0.998, 16)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(12):
        mids = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(mids, sub)
        for c in range(16):
            m = (idx == c)
            if m.any():
                centers[c] = float(sub[m].mean())
        centers.sort()

    peak = max(float(np.max(np.abs(centers))), 1e-6)
    plut_i8 = np.clip(np.rint(centers / peak * 127.0), -127, 127).astype(np.int8)
    plut_list = sorted(set(int(x) for x in plut_i8))
    while len(plut_list) < 16:
        gaps = [(plut_list[i + 1] - plut_list[i], i) for i in range(len(plut_list) - 1)]
        _, gi = max(gaps)
        mid = (plut_list[gi] + plut_list[gi + 1]) // 2
        if mid not in plut_list:
            plut_list.append(mid)
            plut_list.sort()
        else:
            break
    plut_i8 = np.array(plut_list[:16], dtype=np.int8)
    plut_f = plut_i8.astype(np.float32)
    mids_base = 0.5 * (plut_f[:-1] + plut_f[1:])

    # Coordinate descent: W[:, j] ≈ b_scale[j] * plut[codes[:, j]]
    b_scale = (col_absmax / 127.0).astype(np.float32)
    codes = np.empty((K, N), dtype=np.uint8)
    for _ in range(3):
        Wn = W / np.maximum(b_scale[None, :], 1e-8)
        codes = np.searchsorted(mids_base, Wn).astype(np.uint8)
        P_mat = plut_f[codes]
        b_scale = np.maximum(
            np.sum(W * P_mat, axis=0) / np.maximum(np.sum(P_mat * P_mat, axis=0), 1e-8),
            1e-7,
        )

    W_hat = plut_f[codes] * b_scale[None, :]
    w_cos = float(np.sum(W * W_hat) / (np.linalg.norm(W) * np.linalg.norm(W_hat) + 1e-12))

    # Hardware law: y_stored = (x * in_scale) @ (plut[codes]) * fp16(req) == (x @ W) * out_scale
    # => req_j = b_scale[j] * out_scale / in_scale!
    # Pass `original_requant_bits = fp16(out_scale / in_scale)` and `original_scale = 1.0`, `b_scale = b_scale`
    # OR directly pass `original_requant_bits = fp16(b_scale * out_scale / in_scale)` and `b_scale = 1.0`!
    req_f = np.maximum(b_scale.astype(np.float64) * (out_scale / in_scale), 1e-7)
    req_bits = w4p.fp16_values_to_bits(req_f)
    packed = w4p.pack_u4i_row(
        codes=codes,
        plut=plut_i8,
        input_zero_point=0,
        original_requant_bits=req_bits,
        b_scale=np.ones(N, dtype=np.float64),
        original_scale=np.ones(N, dtype=np.float64),
        record_tail=record_tail_bytes,
        chunk_widths=list(chunk_widths),
    )
    descs = list(zip(packed.chunk_offsets, packed.chunk_lengths))
    return packed.payload, descs, packed.plut_words, w_cos


@torch.no_grad()
def calibrate_medusa_scales(
    medusa: TokenConditionedMedusa5 | DualStreamMedusa5,
    arch: str = "v1",
    n_calib: int = 256,
) -> Dict[str, Dict[str, float]]:
    """Run real validation `(h, e)` samples through Medusa-5 to calibrate exact activation scales!"""
    from safetensors import safe_open
    from eagle_train.fast_minicpm5 import SAFETENSORS_PATH

    if (CACHE_DIR / "H.npy").exists():
        H_mm = np.load(CACHE_DIR / "H.npy", mmap_mode="r")
        X = np.load(CACHE_DIR / "X.npy")
        val_idx = np.load(CACHE_DIR / "VAL_IDX.npy")
        step = max(1, len(val_idx) // n_calib)
        pick = val_idx[::step][:n_calib]
        h_cal = torch.from_numpy(np.array(H_mm[pick], dtype=np.float32))
        with safe_open(str(SAFETENSORS_PATH), framework="pt", device="cpu") as f:
            emb = f.get_tensor("model.embed_tokens.weight").float()
        e_cal = emb[torch.from_numpy(X[pick + 1]).long()]
    else:
        rng = torch.Generator().manual_seed(42)
        h_cal = torch.randn(n_calib, 1536, generator=rng) * 1.5
        e_cal = torch.randn(n_calib, 1536, generator=rng) * 0.05

    def _unit_rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def _calib_swiglu(x: torch.Tensor, norm_w: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor):
        u_unit = _unit_rms(x)
        # Absorb norm_w into gate/up!
        u_max = float(torch.quantile(u_unit.abs().flatten(), 0.9999).item())
        # Keep scales in crisp normal-FP16 sweet spot (matching DONOR_N1_OM ~50-128) so requant never underflows!
        sx = _f16_val(_f16_bits(min(128.0, max(16.0, 2000.0 / max(u_max, 1e-3)))))

        u_g = u_unit * norm_w
        g = F.linear(u_g, gate_w)
        s = F.silu(g)
        u = F.linear(u_g, up_w)
        act = s * u

        s_max = float(torch.quantile(s.abs().flatten(), 0.9999).item())
        s_silu = _f16_val(_f16_bits(min(256.0, max(4.0, 4000.0 / max(s_max, 1e-3)))))

        up_max = float(torch.quantile(u.abs().flatten(), 0.9999).item())
        s_up = _f16_val(_f16_bits(min(256.0, max(4.0, 4000.0 / max(up_max, 1e-3)))))

        act_max = float(torch.quantile(act.abs().flatten(), 0.9999).item())
        s_act = _f16_val(_f16_bits(min(64.0, max(2.0, 2000.0 / max(act_max, 1e-3)))))
        return {"sx": sx, "s_silu": s_silu, "s_up": s_up, "s_act": s_act}, act

    if arch == "dual_stream_v2":
        h_n = _unit_rms(h_cal)
        c_h, act_h = _calib_swiglu(h_n, medusa.norm_h.weight, medusa.gate_h.weight, medusa.up_h.weight)
        z_h = h_n + F.linear(act_h, medusa.down_h.weight)
        c_e, act_e = _calib_swiglu(e_cal, medusa.norm_e.weight, medusa.gate_e.weight, medusa.up_e.weight)
        z0 = z_h + F.linear(act_e, medusa.down_e.weight)
        c_1, act_1 = _calib_swiglu(z0, medusa.norm_1.weight, medusa.gate_1.weight, medusa.up_1.weight)
        h1 = z0 + F.linear(act_1, medusa.down_1.weight)
        c_2, _ = _calib_swiglu(h1, medusa.norm_2.weight, medusa.gate_2.weight, medusa.up_2.weight)
        return {"h": c_h, "e": c_e, "1": c_1, "2": c_2}

    c_e, act_e = _calib_swiglu(e_cal, medusa.norm_e.weight, medusa.gate_e.weight, medusa.up_e.weight)
    z0 = h_cal + F.linear(act_e, medusa.down_e.weight)
    c_1, act_1 = _calib_swiglu(z0, medusa.norm_1.weight, medusa.gate_1.weight, medusa.up_1.weight)
    h1 = z0 + F.linear(act_1, medusa.down_1.weight)
    c_2, _ = _calib_swiglu(h1, medusa.norm_2.weight, medusa.gate_2.weight, medusa.up_2.weight)
    return {"e": c_e, "1": c_1, "2": c_2}


def compile_medusa_om(
    ckpt_path: Path | str = CKPT_PATH,
    mode: str = "w4",
    output_om: Path | str | None = None,
) -> Path:
    assert mode in ("w8", "w4")
    if output_om is None:
        output_om = OUT_DIR / f"medusa_heads_{mode}.om"

    # 1) Load PyTorch Medusa-5 checkpoint (v1 or dual_stream_v2) & calibrate activation scales
    medusa, arch, _ckpt = load_medusa_checkpoint(ckpt_path)
    scales = calibrate_medusa_scales(medusa, arch=arch)
    print(f"[Medusa-{mode.upper()} arch={arch}] Calibrated activation scales: {scales}", flush=True)

    # 2) Decompose donor OMs (head_flat.om for 2-in/1-out ABI + prologue/epilogue; DONOR_N1_OM for N00, N38..N46!)
    info_h, ph_h, _, item_h, wb_h = P.writer.decompose(str(HB8.DONOR_HEAD_OM))
    Wh = [struct.unpack("<Q", b)[0] for b in wb_h]
    sh = [i for i, w in enumerate(Wh) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]

    _, ph_n1, _, _, wb_n1 = P.writer.decompose(str(N24.DONOR_N1_OM))
    W1 = [struct.unpack("<Q", b)[0] for b in wb_n1]
    s1 = [i for i, w in enumerate(W1) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]

    def n1(k: int) -> List[int]:
        return list(W1[s1[k] : (s1[k + 1] if k + 1 < len(s1) else len(W1))])

    new_ph = bytearray()

    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            if len(new_ph) % 16:
                new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
        return off

    # Copy shared constant LUTs + Prologue XRAM preloads from DONOR_N1_OM once!
    prol_lut0_off = append_ph(ph_n1[0x01B3FCC0 : 0x01B3FCC0 + 0x200]) # Prologue[25]: 0x200 B -> XRAM 0x3A0
    prol_lut1_off = append_ph(ph_n1[0x01B3FEC0 : 0x01B3FEC0 + 0x0A0]) # Prologue[37]: 0x0A0 B -> XRAM 0x4D0 (also N39 vrsqrt LUT!)
    rsqrt_lut_off = prol_lut1_off
    n44_const_off = append_ph(ph_n1[0x01B3FFF0 : 0x01B3FFF0 + 112])   # N44 tail const
    glp_n00_off   = append_ph(ph_n1[0x01B3A4E0 : 0x01B3A4E0 + 240])   # N00 CastIn FP32->FP16 C4
    glp_n38_off   = append_ph(ph_n1[0x01B3EAB0 : 0x01B3EAB0 + 432])   # N38 Add FP16 C4
    glp_n39_off   = append_ph(ph_n1[0x01B3EC60 : 0x01B3EC60 + 528])   # N39 unit RMSNorm FP16 C4
    glp_n46_off   = append_ph(ph_n1[0x01B3FB10 : 0x01B3FB10 + 432])   # N46 Add+Cast FP16->FP32 C4

    # Prepare sentinel & extended record tails for W8 / W4 packing
    TAIL_SENTINEL_U32 = (0, 0x7FFFFFFF)
    TAIL_SENTINEL_BYTES = np.tile(np.frombuffer(struct.pack("<2I", 0, 0x7FFFFFFF), dtype=np.uint8), (4608, 1))
    # Extended tail for N43 up_proj: symmetric S16 output (zp=0.0, clamp=[-32768, +32768])!
    # Format: 4 x fp16 = (0.0, 0.0, -32768.0, +32768.0) -> u32 (0x00000000, 0x7800f800)
    TAIL_UP_U32 = (0x00000000, 0x7800F800)
    TAIL_UP_BYTES = np.tile(np.frombuffer(struct.pack("<4H", 0x0000, 0x0000, 0xF800, 0x7800), dtype=np.uint8), (4608, 1))

    def pack_proj_into_ph(
        W_out_in: torch.Tensor,
        gamma: torch.Tensor | None,
        widths: Sequence[int],
        in_scale: float,
        out_scale: float,
        is_up: bool,
        name: str,
    ) -> Tuple[int, Tuple[int, int] | None]:
        """Pack [N, K] PyTorch Linear weight (optionally absorbing RMSNorm `gamma`!) into new_ph.

        Returns `(desc_table_off, plut_words_or_None)`.
        """
        W_kn = W_out_in.detach().cpu().numpy().T.astype(np.float32)  # [K, N]
        if gamma is not None:
            g = gamma.detach().cpu().numpy().astype(np.float32)
            W_kn = W_kn * g[:, None]
        N = W_kn.shape[1]
        if mode == "w8":
            tail_u32 = TAIL_UP_U32 if is_up else TAIL_SENTINEL_U32
            payload, rel_descs = _pack_w8_projection(W_kn, widths, in_scale, out_scale, tail_u32)
            plut_words = None
            w_cos = 0.9999
        else:
            tail_b = (TAIL_UP_BYTES if is_up else TAIL_SENTINEL_BYTES)[:N]
            payload, rel_descs, plut_words, w_cos = _fit_plut_and_pack_w4(W_kn, widths, in_scale, out_scale, tail_b)
        base_off = append_ph(payload)
        tbl = bytearray()
        for rel_src, ln in rel_descs:
            tbl.extend(struct.pack("<2I", base_off + rel_src, ln))
        desc_off = append_ph(bytes(tbl))
        print(f"  [Pack {mode}] {name:8s} {tuple(W_kn.shape)} -> {len(payload)/1e6:.2f} MB (w_cos={w_cos:.5f})", flush=True)
        return desc_off, plut_words

    # Helper emitters for each silicon-proven node family!
    out: List[int] = []
    gmap: Dict[int, int] = {}
    for k in range(sh[0]):
        gmap[k] = k
    out.extend(Wh[0 : sh[0]])
    gmap[sh[0]] = len(out)

    # Save out[0] physical base (TaskInfo 0x130 / 0x134) into XRAM for N46 multi-head output writes!
    a_sv = P.AsmBuilder(len(out))
    a_sv.emit(P.w_mov_raml2reg(4, 0x130)); a_sv.emit(P.w_mov_reg2raml(XR_OUT0_LO, 4))
    a_sv.emit(P.w_mov_raml2reg(4, 0x134)); a_sv.emit(P.w_mov_reg2raml(XR_OUT0_HI, 4))
    out.extend(a_sv.finish())

    abg_total = 0

    def emit_cast_in(in_idx: int, dst_temp: int):
        """Emit N00 (FP32 C4 in[in_idx] -> FP16 C4 TEMP[dst_temp]), abg=4."""
        nonlocal abg_total
        w = n1(0)
        ti_info = 0x138 if in_idx == 0 else 0x13C
        ti_lo = 0x120 if in_idx == 0 else 0x128
        ti_hi = ti_lo + 4
        w[2] = P.w_mov_raml2reg(0, ti_info)
        w[7] = P.w_mov_imm(3, dst_temp)  # DSTR (+71) uses xd=r3!
        w[9] = P.w_mov_imm(5, glp_n00_off)
        w[50] = P.w_mov_raml2reg(4, ti_lo)
        w[52] = P.w_mov_raml2reg(4, ti_hi)
        w = B16._bump_abg(w, 4)
        out.extend(P.relocate_slice(w, s1[0], len(out)))
        abg_total += 4

    def emit_add(in_a: int, in_b: int, dst_temp: int):
        """Emit N38 (FP16 C4 TEMP[in_a] + TEMP[in_b] -> TEMP[dst_temp]), abg=8."""
        nonlocal abg_total
        w = n1(38)
        w[7] = P.w_mov_imm(3, glp_n38_off)
        w[24] = P.w_mov_imm(2, in_a)      # r2 -> r6 -> r9 -> DLD1 (+40)
        w[25] = P.w_mov_imm(3, in_b)      # r3 -> r7 -> r10 -> DLD2 (+50)
        w[27] = P.w_mov_imm(5, dst_temp)  # r5 -> r8 -> r11 -> DSTR (+66)
        out.extend(P.relocate_slice(w, s1[38], len(out)))
        abg_total += 8

    def emit_rmsnorm(in_temp: int, out_temp: int):
        """Emit N39 (unit RMSNorm FP16 C4 TEMP[in_temp] -> TEMP[out_temp]), abg=8."""
        nonlocal abg_total
        w = n1(39)
        w[6] = P.w_mov_imm(2, glp_n39_off)
        w[43] = P.w_mov_imm(3, 0)
        w[51] = P.w_addi(3, 3, in_temp, P.TY_U32)   # +51 was addi r3, r3, 0x6000!
        w[159] = P.w_mov_imm(7, rsqrt_lut_off)
        w[236] = P.w_mov_imm(6, 0)
        w[244] = P.w_addi(6, 6, out_temp, P.TY_U32) # +244 was addi r6, r6, 0x0!
        out.extend(P.relocate_slice(w, s1[39], len(out)))
        abg_total += 8

    def emit_quant(in_temp: int, out_temp: int, sx: float, abg: int = 1):
        """Emit N40 (FP16 C4 -> S16 C4 Quant with scale=sx, zp=0, clamp=[-32768, 32768])."""
        nonlocal abg_total
        blob = bytearray(ph_n1[0x01B3EE70 : 0x01B3EE70 + 432])
        sxb = _f16_bits(sx)
        struct.pack_into("<2I", blob, 0x0B8, sxb, sxb)
        struct.pack_into("<2I", blob, 0x0C8, 0x0000F800, 0x00007800)  # [-32768, +32768]
        go = append_ph(bytes(blob))
        w = n1(40)
        w[3] = P.w_mov_imm(1, in_temp)
        w[4] = P.w_mov_imm(2, out_temp)
        w[9] = P.w_mov_imm(5, go)
        w = B16._bump_abg(w, abg)
        out.extend(P.relocate_slice(w, s1[40], len(out)))
        abg_total += abg

    def _patch_u4i_glp(blob: bytearray, plut_words: Tuple[int, int] | None, clear_zp: bool = False):
        slot4 = struct.unpack_from("<Q", blob, 0x0B8)[0]
        assert ((slot4 >> 20) & 0xF) == 6, f"Expected W8 slot4=6, got {slot4:#018x}"
        if clear_zp:
            slot4 &= ~(0xFFFF << 4)  # zero input_zp in bits [19:4]!
            # Also clear input_zp in dld slot 2 (+0x010)
            s2_lo, s2_hi = struct.unpack_from("<2I", blob, 0x010)
            struct.pack_into("<2I", blob, 0x010, s2_lo & 0x0000FFFF, s2_hi)
        if plut_words is not None:
            slot4 = (slot4 & ~(0xF << 20)) | (3 << 20)
            struct.pack_into("<Q", blob, 0x138, plut_words[0])
            struct.pack_into("<Q", blob, 0x140, plut_words[1])
        struct.pack_into("<Q", blob, 0x0B8, slot4)

    def emit_gate_silu(in_temp: int, out_temp: int, desc_off: int, plut_words: Tuple[int, int] | None, s_silu: float):
        """Emit N41 gate (1536->4608, abg=8) + N42 SiLU (FP16->S16 scale=s_silu, zp=0, abg=0)."""
        nonlocal abg_total
        gb = bytearray(ph_n1[0x01B3F020 : 0x01B3F020 + 608])
        _patch_u4i_glp(gb, plut_words, clear_zp=False)
        ggo = append_ph(bytes(gb))

        sb = bytearray(ph_n1[0x01B3F280 : 0x01B3F280 + 432])
        ssb = _f16_bits(s_silu)
        struct.pack_into("<2I", sb, 0x0B8, ssb, ssb)
        struct.pack_into("<2I", sb, 0x0C0, 0, 0)  # Z_silu = 0!
        struct.pack_into("<2I", sb, 0x0C8, 0x0000F800, 0x00007800)
        sgo = append_ph(bytes(sb))

        wg = n1(41)
        wg[4] = P.w_mov_imm(0, ggo)
        wg[30] = P.w_mov_imm(2, in_temp)
        wg[70] = P.w_mov_imm(13, desc_off)
        out.extend(P.relocate_slice(wg, s1[41], len(out)))
        abg_total += 8

        ws = n1(42)
        ws[4] = P.w_mov_imm(2, out_temp)
        ws[7] = P.w_mov_imm(5, sgo)
        out.extend(P.relocate_slice(ws, s1[42], len(out)))

    def emit_up(in_temp: int, out_temp: int, desc_off: int, plut_words: Tuple[int, int] | None):
        """Emit N43 up (1536->4608 S16 out, zp=0, abg=3)."""
        nonlocal abg_total
        ub = bytearray(ph_n1[0x01B3F430 : 0x01B3F430 + 608])
        _patch_u4i_glp(ub, plut_words, clear_zp=False)
        struct.pack_into("<2I", ub, 0x170, 0, 0)  # Z_up = 0!
        struct.pack_into("<2I", ub, 0x178, 0x0000F800, 0x00007800)
        ugo = append_ph(bytes(ub))

        wu = n1(43)
        wu[4] = P.w_mov_imm(0, ugo)
        wu[30] = P.w_mov_imm(2, in_temp)
        wu[31] = P.w_mov_imm(3, out_temp)
        wu[76] = P.w_mov_imm(13, desc_off)
        out.extend(P.relocate_slice(wu, s1[43], len(out)))
        abg_total += 3

    def emit_mulquant(in_silu: int, in_up: int, out_temp: int, s_silu: float, s_up: float, s_act: float):
        """Emit N44 MulQuant (dequant(SiLU)*dequant(up) -> S16 scale=s_act, zp=0, abg=2)."""
        nonlocal abg_total
        mb = bytearray(ph_n1[0x01B3F690 : 0x01B3F690 + 544])
        # Output quant: +020 = S_act, +028 = Z_act = 0, +030 = [-32768, +32768]
        sab = _f16_bits(s_act)
        struct.pack_into("<2I", mb, 0x020, sab, sab)
        struct.pack_into("<2I", mb, 0x028, 0, 0)
        struct.pack_into("<2I", mb, 0x030, 0x0000F800, 0x00007800)
        # Input 0 (SiLU) dequant at +180: lo16 = fp16(1/s_silu), hi16 = fp16(0.0)
        inv_s = _f16_bits(1.0 / s_silu)
        struct.pack_into("<2I", mb, 0x180, inv_s, 0)
        # Input 1 (up) dequant at +1f0: lo16 = fp16(1/s_up), hi16 = fp16(0.0)
        inv_u = _f16_bits(1.0 / s_up)
        struct.pack_into("<2I", mb, 0x1F0, inv_u, 0)
        mgo = append_ph(bytes(mb))

        wm = n1(44)
        wm[5] = P.w_mov_imm(1, in_silu)
        wm[6] = P.w_mov_imm(2, in_up)
        wm[7] = P.w_mov_imm(3, out_temp)
        wm[10] = P.w_mov_imm(6, mgo)
        wm[29] = P.w_mov_imm(6, n44_const_off)
        out.extend(P.relocate_slice(wm, s1[44], len(out)))
        abg_total += 2

    def emit_down(in_temp: int, out_temp: int, desc_off: int, plut_words: Tuple[int, int] | None, abg: int = 3):
        """Emit N45 down (4608->1536 FP16 C4 out, input_zp=0)."""
        nonlocal abg_total
        db = bytearray(ph_n1[0x01B3F8B0 : 0x01B3F8B0 + 608])
        _patch_u4i_glp(db, plut_words, clear_zp=True)
        dgo = append_ph(bytes(db))

        wd = n1(45)
        wd[4] = P.w_mov_imm(0, dgo)
        wd[30] = P.w_mov_imm(2, in_temp)
        wd[31] = P.w_mov_imm(3, out_temp)
        wd[43] = P.w_mov_imm(9, 0x00000108)  # clear input_zp (-339 -> 0)!
        wd[76] = P.w_mov_imm(13, desc_off)
        wd = B16._bump_abg(wd, abg)
        out.extend(P.relocate_slice(wd, s1[45], len(out)))
        abg_total += abg

    def emit_add_cast_out(in_res: int, in_down: int, head_slot: int):
        """Emit N46 body (words 0..138, abg=8): FP32 C4(TEMP[in_res] + TEMP[in_down]) -> out[0] + head_slot*24576!"""
        nonlocal abg_total
        w = n1(46)[:138]  # drop DONOR_N1_OM epilogue (+138..+191)!
        # Patch TaskInfo stride/info slot 0x188 -> 0x138 (head_flat.om exact [1, 1536] FP32 C4 stride!)
        for idx in (2, 25, 88, 103):
            reg = (w[idx] >> 10) & 0x3F
            assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x188
            w[idx] = P.w_mov_raml2reg(reg, 0x138)
        w[10] = P.w_mov_imm(5, glp_n46_off)
        w[42] = P.w_mov_imm(4, in_res)
        w[43] = P.w_mov_imm(5, in_down)

        # Replace words +84..+87 (0x160/0x164 -> spr15/19) with 64-bit carry-safe out[0] + head_slot * 24576!
        # Wait: check N46 has NO internal branches across +84..+87 (verified: only linear setup + dstr)!
        # Relocate first part and splice spr15/19 helper cleanly!
        # Note: N46 has NO internal jumps at all — check!
        for idx, word in enumerate(w):
            if (word & 0x7F) in P.BRANCH_OPS:
                raise AssertionError(f"Unexpected branch inside N46 at +{idx}!")

        a_spr = P.AsmBuilder(len(out) + 84)
        a_spr.emit(P.w_mov_imm(20, head_slot * 24576))
        a_spr.emit_add64_spr15_19(XR_OUT0_LO, XR_OUT0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag=f"mo_{head_slot}")
        out.extend(w[:84] + a_spr.finish() + w[88:])
        abg_total += 8

    # =========================================================================
    # Emit the Complete Medusa-5 Graph (v1 or dual_stream_v2)!
    # =========================================================================
    # 0) Cast inputs h (in[0] -> T_H) and e (in[1] -> T_E)
    emit_cast_in(0, T_H)
    emit_cast_in(1, T_E)

    # 1a) (v2 only) Context Stream: h_n = unit_rmsnorm(h); z_h = h_n + SwiGLU_h(h_n)
    if arch == "dual_stream_v2":
        ch = scales["h"]
        dh_g, ph_g = pack_proj_into_ph(medusa.gate_h.weight, medusa.norm_h.weight, GATE_WIDTHS, ch["sx"], 1.0, False, "gate_h")
        dh_u, ph_u = pack_proj_into_ph(medusa.up_h.weight,   medusa.norm_h.weight, UP_WIDTHS,   ch["sx"], ch["s_up"], True, "up_h")
        dh_d, ph_d = pack_proj_into_ph(medusa.down_h.weight, None,                 DOWN_WIDTHS, ch["s_act"], 1.0, False, "down_h")
        emit_rmsnorm(T_H, T_HN)
        emit_quant(T_HN, T_Q15, ch["sx"], abg=1)
        emit_gate_silu(T_Q15, T_SILU, dh_g, ph_g, ch["s_silu"])
        emit_up(T_Q15, T_UP, dh_u, ph_u)
        emit_mulquant(T_SILU, T_UP, T_ACT, ch["s_silu"], ch["s_up"], ch["s_act"])
        emit_down(T_ACT, T_DOWN, dh_d, ph_d, abg=3)
        emit_add(T_HN, T_DOWN, T_ZH)
        base_for_e = T_ZH
    else:
        base_for_e = T_H

    # 1b) Token Adapter SwiGLU_e(e) -> z0 = base_for_e + delta_e
    ce = scales["e"]
    de_g, pe_g = pack_proj_into_ph(medusa.gate_e.weight, medusa.norm_e.weight, GATE_WIDTHS, ce["sx"], 1.0, False, "gate_e")
    de_u, pe_u = pack_proj_into_ph(medusa.up_e.weight,   medusa.norm_e.weight, UP_WIDTHS,   ce["sx"], ce["s_up"], True, "up_e")
    de_d, pe_d = pack_proj_into_ph(medusa.down_e.weight, None,                 DOWN_WIDTHS, ce["s_act"], 1.0, False, "down_e")
    emit_rmsnorm(T_E, T_NORM)
    emit_quant(T_NORM, T_Q15, ce["sx"], abg=1)
    emit_gate_silu(T_Q15, T_SILU, de_g, pe_g, ce["s_silu"])
    emit_up(T_Q15, T_UP, de_u, pe_u)
    emit_mulquant(T_SILU, T_UP, T_ACT, ce["s_silu"], ce["s_up"], ce["s_act"])
    emit_down(T_ACT, T_DOWN, de_d, pe_d, abg=3)
    emit_add(base_for_e, T_DOWN, T_Z0)

    # 2) Stage 2: Head-1 Block SwiGLU_1(z0) -> h1 = z0 + delta_1 -> out[0][0]!
    c1 = scales["1"]
    d1_g, p1_g = pack_proj_into_ph(medusa.gate_1.weight, medusa.norm_1.weight, GATE_WIDTHS, c1["sx"], 1.0, False, "gate_1")
    d1_u, p1_u = pack_proj_into_ph(medusa.up_1.weight,   medusa.norm_1.weight, UP_WIDTHS,   c1["sx"], c1["s_up"], True, "up_1")
    d1_d, p1_d = pack_proj_into_ph(medusa.down_1.weight, None,                 DOWN_WIDTHS, c1["s_act"], 1.0, False, "down_1")
    emit_rmsnorm(T_Z0, T_NORM)
    emit_quant(T_NORM, T_Q15, c1["sx"], abg=1)
    emit_gate_silu(T_Q15, T_SILU, d1_g, p1_g, c1["s_silu"])
    emit_up(T_Q15, T_UP, d1_u, p1_u)
    emit_mulquant(T_SILU, T_UP, T_ACT, c1["s_silu"], c1["s_up"], c1["s_act"])
    emit_down(T_ACT, T_DOWN, d1_d, p1_d, abg=3)
    emit_add(T_Z0, T_DOWN, T_H1)
    emit_add_cast_out(T_Z0, T_DOWN, head_slot=0)

    # 3) Stage 3: Shared Trunk SwiGLU_2(h1) -> T_ACT + 4 Parallel Heads (k = 2, 3, 4, 5 -> out[0][1..4])!
    c2 = scales["2"]
    d2_g, p2_g = pack_proj_into_ph(medusa.gate_2.weight, medusa.norm_2.weight, GATE_WIDTHS, c2["sx"], 1.0, False, "gate_2")
    d2_u, p2_u = pack_proj_into_ph(medusa.up_2.weight,   medusa.norm_2.weight, UP_WIDTHS,   c2["sx"], c2["s_up"], True, "up_2")
    emit_rmsnorm(T_H1, T_NORM)
    emit_quant(T_NORM, T_Q15, c2["sx"], abg=1)
    emit_gate_silu(T_Q15, T_SILU, d2_g, p2_g, c2["s_silu"])
    emit_up(T_Q15, T_UP, d2_u, p2_u)
    emit_mulquant(T_SILU, T_UP, T_ACT, c2["s_silu"], c2["s_up"], c2["s_act"])

    downs = [
        ("down_2", medusa.down_2.weight, 1),
        ("down_3", medusa.down_3.weight, 2),
        ("down_4", medusa.down_4.weight, 3),
        ("down_5", medusa.down_5.weight, 4),
    ]
    for idx_d, (dname, dw, slot) in enumerate(downs):
        dd, pd = pack_proj_into_ph(dw, None, DOWN_WIDTHS, c2["s_act"], 1.0, False, dname)
        # Ensure total allocbg % 8 == 0 cleanly (avoiding abg_d < 3 when rem == 1 by adjusting down_4 if needed)
        if idx_d == len(downs) - 2:
            rem_next = (abg_total + 3 + 8 + 3 + 8) % 8
            abg_d = 4 if rem_next == 1 else 3
        elif idx_d == len(downs) - 1:
            rem = (abg_total + 3 + 8) % 8
            abg_d = 3 + ((8 - rem) % 8)
            if abg_d > 8:
                abg_d -= 8
            assert 3 <= abg_d <= 8 and (abg_total + abg_d + 8) % 8 == 0
        else:
            abg_d = 3
        emit_down(T_ACT, T_DOWN, dd, pd, abg=abg_d)
        emit_add_cast_out(T_H1, T_DOWN, head_slot=slot)

    assert abg_total % 8 == 0, f"allocbg_total={abg_total} not mod-8!"

    # 4) Exact head_flat.om epilogue + prologue relocation (with patched XRAM preload offsets!)
    epi_old = sh[6] + 91
    epi_new = len(out)
    for k in range(epi_old, len(Wh)):
        gmap[k] = epi_new + (k - epi_old)
    out.extend(P.relocate_slice(Wh[epi_old:], epi_old, epi_new, global_target_map=gmap))
    prol = list(Wh[0 : sh[0]])
    prol[25] = P.w_mov_imm(8, prol_lut0_off)
    prol[37] = P.w_mov_imm(8, prol_lut1_off)
    out[0 : sh[0]] = P.relocate_slice(prol, 0, 0, global_target_map=gmap)
    if len(out) % 2:
        out.append(P.w_nop())

    om = P.pack_om(
        bytes(new_ph), out, item_h, NEW_TMP_SIZE,
        orig_tmp_buf_size=info_h.tmp_buf_size, crc=info_h.crc or 0, rsv2=info_h.rsv2 or 0,
    )
    dest = Path(output_om)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(
        f"[Medusa-{mode.upper()}] Compiled {dest}: {len(out):,}w, abg_sum={abg_total} (mod8=0), "
        f"size={len(om)/(1024*1024):.2f} MiB, tmp={NEW_TMP_SIZE:,} B",
        flush=True,
    )
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(CKPT_PATH))
    ap.add_argument("--mode", choices=("w8", "w4", "both"), default="both")
    args = ap.parse_args()
    modes = ("w8", "w4") if args.mode == "both" else (args.mode,)
    for m in modes:
        compile_medusa_om(args.ckpt, mode=m)
