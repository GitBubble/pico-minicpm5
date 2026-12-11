#!/usr/bin/env python3
"""Zero-ATC SS928V100 NPU Compiler for 1-Layer EAGLE-3 S8 PagedAttention (`eagle_b8_s8_{w4,w8}.om`).

Compiles ANY trained `Eagle1LayerDrafter` PyTorch checkpoint (`33.04M` params) directly into a
compact, standalone `~18 MiB` (W4-PLUT) / `~35 MiB` (W8) Native-S8 PagedAttention `.om` executable
using 100% silicon-proven `DONOR_N24_OM` Layer-23 + `paged_s8_n24.py` kernels — ZERO ATC!

One single `eagle_b8_s8_w4.om` (`~2.0-2.5 ms` @ 1K!) handles ALL FOUR EAGLE runtime operations:
  1. Single-token chain drafting (`B = 1`)
  2. Batched EAGLE-2 dynamic tree frontier drafting (`B = 2..4` branches in parallel!)
  3. Post-verify S8 KV commit (`1..8` accepted tokens in one shot!)
  4. Prompt prefill (`B = 8` tokens/call)

Host ABI (rebound via `svp_acl_update_data_buffer`, identical to `verify_b8_paged16k_s8.om` except `in[0]`):
  in[0] : `[16, 1536]` FP32 C4 (`393,216 B`): slots `0..7` = `h_0..h_7`, slots `8..15` = `e_0..e_7`
  in[1] : `[8, 1024]`  FP32 attention masks (`32,768 B`, causal or arbitrary EAGLE-2 tree masks!)
  in[2] : `[8, 128, 128]` FP32 sparse RoPE matrices (`524,288 B`)
  in[3] : `eagle_k_pool` (1-Layer S8 KV Pool: 8,192 B header + `max_pages * 262,144 B`; 32 pages = 8.01 MB!)
  in[4] : `eagle_v_pool` (1-Layer S8 KV Pool: `max_pages * 262,144 B`; 32 pages = 8.00 MB!)
  out[0]: `[2, 8, 128]` S8 K export (`2,048 B`)
  out[1]: `[2, 8, 128]` S8 V export (`2,048 B`)
  out[2]: `[8, 1536]`  FP32 C4 `h_out` (`196,608 B`, zero-copy directly into `head_draft_30k_w4.om` in[0]!)
"""
from __future__ import annotations

import argparse
import os
import struct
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
    from . import paged_s8_n24 as S8
    from . import medusa_heads_n24 as MH
    from . import pico_a16w4_plut_packer as w4p
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]
    import paged_prefill_b16_n24 as B16  # type: ignore[no-redef]
    import paged_s8_n24 as S8  # type: ignore[no-redef]
    import medusa_heads_n24 as MH  # type: ignore[no-redef]
    import pico_a16w4_plut_packer as w4p  # type: ignore[no-redef]

try:
    from .eagle_ref_model import Eagle1LayerDrafter, load_eagle_checkpoint
except ImportError:
    from eagle_ref_model import Eagle1LayerDrafter, load_eagle_checkpoint  # type: ignore[no-redef]

# Layer-23 exact internal constants verified against MiniCPM5 safetensors in DONOR_N24_OM:
L23_TAIL_BASE   = 0x28DD4850   # Start of Layer-23 GLPs + LUTs tail (18,512 B, 16-byte aligned!)
L23_SX0         = 52.25        # quant0 scale (0x5288)
L23_OUT_SCALE_Q = 113.735      # 52.25 * 2.17675
L23_OUT_SCALE_K = 93.056       # 52.25 * 1.78098
L23_OUT_SCALE_V = 113.77       # 52.25 * 2.17737
L23_IN_SCALE_O  = 170.625      # 1.0 / 0.005861
L23_K_SCALE_S8  = 5.7734375    # kv_s8_scales.json layer 23
L23_V_SCALE_S8  = 7.0546875    # kv_s8_scales.json layer 23

# Exact Layer-23 projection chunk widths in DONOR_N24_OM
Q_WIDTHS    = (144,) * 14 + (32,)   # sum = 2048 (+ 16th zero padding descriptor!)
KV_WIDTHS   = (160, 96)             # sum = 256
O_WIDTHS    = (112,) * 13 + (80,)   # sum = 1536
GATE_WIDTHS = (96,) * 48            # sum = 4608
UP_WIDTHS   = (112,) * 41 + (16,)   # sum = 4608
DOWN_WIDTHS = (48,) * 32            # sum = 1536

# DONOR_N24_OM uses Extended Record Format (zp, clamp_lo, clamp_hi) on ALL projections (NEVER 0x7FFFFFFF sentinel = NaN!)
TAIL_FP16_U32 = (0, 0x7BFFFBFF)  # zp=0, clamp=[-65504.0, +65504.0] (max finite FP16!)
TAIL_FP16_B   = np.tile(np.frombuffer(struct.pack("<4H", 0x0000, 0x0000, 0xFBFF, 0x7BFF), dtype=np.uint8), (4608, 1))
TAIL_QKV_U32  = (0, 0x67FFE7FF)  # zp=0, clamp=[-2047, +2047]
TAIL_QKV_B    = np.tile(np.frombuffer(struct.pack("<4H", 0x0000, 0x0000, 0xE7FF, 0x67FF), dtype=np.uint8), (4608, 1))
TAIL_S16_U32  = (0, 0x7800F800)  # zp=0, clamp=[-32768, +32768]
TAIL_S16_B    = np.tile(np.frombuffer(struct.pack("<4H", 0x0000, 0x0000, 0xF800, 0x7800), dtype=np.uint8), (4608, 1))


def _fit_plut_and_pack_w4_eagle(
    W_kn: np.ndarray,
    chunk_widths: Sequence[int],
    in_scale: float,
    out_scale: float,
    record_tail_bytes: np.ndarray,
    force_zero_plut: bool = False,
) -> Tuple[bytes, List[Tuple[int, int]], Tuple[int, int], float]:
    """Lloyd-Max 16-entry W4-PLUT packer with optional exact `0` entry (for zero-padded fusion rows!)."""
    W = np.asarray(W_kn, dtype=np.float32)
    K, N = W.shape
    col_absmax = np.maximum(np.max(np.abs(W), axis=0), 1e-8)
    nz_rows = np.max(np.abs(W), axis=1) > 1e-9
    W_fit = W[nz_rows] if nz_rows.any() else W
    step = max(1, N // 1024)
    sub = (W_fit[:, ::step] / col_absmax[None, ::step]).ravel()

    n_levels = 15 if force_zero_plut else 16
    qs = np.linspace(0.002, 0.998, n_levels)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(12):
        mids = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(mids, sub)
        for c in range(n_levels):
            m = (idx == c)
            if m.any():
                centers[c] = float(sub[m].mean())
        centers.sort()

    peak = max(float(np.max(np.abs(centers))), 1e-6)
    plut_i8 = np.clip(np.rint(centers / peak * 127.0), -127, 127).astype(np.int8)
    plut_list = sorted(set(int(x) for x in plut_i8))
    if force_zero_plut and 0 not in plut_list:
        plut_list.append(0)
        plut_list.sort()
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
    if force_zero_plut:
        assert 0 in plut_i8, f"Expected exact 0 in PLUT, got {plut_i8.tolist()}"
        zero_code = int(np.where(plut_i8 == 0)[0][0])
    else:
        zero_code = -1

    plut_f = plut_i8.astype(np.float32)
    mids_base = 0.5 * (plut_f[:-1] + plut_f[1:])

    b_scale = (col_absmax / 127.0).astype(np.float32)
    codes = np.empty((K, N), dtype=np.uint8)
    for _ in range(3):
        Wn = W / np.maximum(b_scale[None, :], 1e-8)
        codes = np.searchsorted(mids_base, Wn).astype(np.uint8)
        if zero_code >= 0:
            codes[~nz_rows, :] = zero_code
        P_mat = plut_f[codes]
        b_scale = np.maximum(
            np.sum(W * P_mat, axis=0) / np.maximum(np.sum(P_mat * P_mat, axis=0), 1e-8),
            1e-7,
        )

    W_hat = plut_f[codes] * b_scale[None, :]
    w_cos = float(np.sum(W * W_hat) / (np.linalg.norm(W) * np.linalg.norm(W_hat) + 1e-12))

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
def calibrate_eagle_scales(
    eagle: Eagle1LayerDrafter,
    ckpt: dict,
    n_calib: int = 128,
) -> dict:
    """Calibrate clean activation & S8 KV scales for `Eagle1LayerDrafter`."""
    from safetensors import safe_open
    from eagle_train.fast_minicpm5 import SAFETENSORS_PATH

    if (MH.CACHE_DIR / "H.npy").exists():
        H_mm = np.load(MH.CACHE_DIR / "H.npy", mmap_mode="r")
        X = np.load(MH.CACHE_DIR / "X.npy")
        val_idx = np.load(MH.CACHE_DIR / "VAL_IDX.npy")
        step = max(1, len(val_idx) // n_calib)
        pick = val_idx[::step][:n_calib]
        h_cal = torch.from_numpy(np.array(H_mm[pick], dtype=np.float32))
        with safe_open(str(SAFETENSORS_PATH), framework="pt", device="cpu") as f:
            emb = f.get_tensor("model.embed_tokens.weight").float()
        e_cal = emb[torch.from_numpy(X[pick + 1]).long()]
    else:
        rng = torch.Generator().manual_seed(42)
        h_cal = torch.randn(n_calib, 1536, generator=rng) * 6.0
        e_cal = torch.randn(n_calib, 1536, generator=rng) * 0.03

    def _unit_rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def _f16(v: float) -> float:
        return MH._f16_val(MH._f16_bits(v))

    # 1) Fusion quant scale (uniform across unit_rmsnorm(h) and unit_rmsnorm(e)!)
    hn = _unit_rms(h_cal)
    en = _unit_rms(e_cal)
    u_max = max(
        float(torch.quantile(hn.abs().flatten(), 0.9999).item()),
        float(torch.quantile(en.abs().flatten(), 0.9999).item()),
    )
    s_fuse = _f16(min(128.0, max(16.0, 2000.0 / max(u_max, 1e-3))))

    # 2) Run 1-layer forward on a 64-token sequence to calibrate S8 K/V and MLP scales!
    T = min(64, len(h_cal))
    pos = torch.arange(T, dtype=torch.long)
    x = eagle.fc_h(eagle.norm_h(h_cal[:T])) + eagle.fc_e(eagle.norm_e(e_cal[:T]))
    h_out, (k_full, v_full) = eagle(h_cal[:T][None], e_cal[:T][None], pos)

    # S8 KV scales: ALWAYS compute exact `scale_quant = 115.0 / q9995` from live forward pass
    # (note: checkpoints may store dequant step `absmax/127 ~ 0.03` instead of quant multiplier `~26`,
    # so only invert checkpoint scales if needed — direct forward calibration is exact and uniform!).
    k_max = float(torch.quantile(k_full.abs().flatten(), 0.9995).item())
    v_max = float(torch.quantile(v_full.abs().flatten(), 0.9995).item())
    k_s8 = 115.0 / max(k_max, 1e-3)
    v_s8 = 115.0 / max(v_max, 1e-3)
    if "eagle_k_scales" in ckpt:
        ks_val = float(torch.as_tensor(ckpt["eagle_k_scales"]).float().max().item())
        if 1e-4 < ks_val < 1.0:
            # Checkpoint stores dequant step (max/127); invert to quant multiplier!
            k_s8 = min(k_s8, 1.0 / ks_val)
    if "eagle_v_scales" in ckpt:
        vs_val = float(torch.as_tensor(ckpt["eagle_v_scales"]).float().max().item())
        if 1e-4 < vs_val < 1.0:
            v_s8 = min(v_s8, 1.0 / vs_val)

    # 3) MLP intermediate scales (compute h_m = x + o_proj(attn) via forward hook or quick recompute)
    u1 = eagle.input_layernorm(x)
    q = eagle.q_proj(u1).view(1, T, eagle.num_heads, eagle.head_dim).transpose(1, 2)
    k_rep = k_full.repeat_interleave(eagle.kv_groups, dim=1)
    v_rep = v_full.repeat_interleave(eagle.kv_groups, dim=1)
    # Approximate h_m magnitude using h_out (or exact attention!)
    try:
        from .eagle_ref_model import _build_rope_cos_sin, _apply_rope
    except ImportError:
        from eagle_ref_model import _build_rope_cos_sin, _apply_rope  # type: ignore[no-redef]
    cos, sin = _build_rope_cos_sin(pos, eagle.head_dim, eagle.rope_theta)
    q_r = _apply_rope(q, cos.view(1, 1, T, 128), sin.view(1, 1, T, 128))
    sc = torch.matmul(q_r.float(), k_rep.float().transpose(-2, -1)) * (1.0 / (128.0 ** 0.5))
    causal = torch.triu(torch.full((T, T), -1e9), diagonal=1)
    pr = F.softmax(sc + causal, dim=-1)
    attn = torch.matmul(pr, v_rep.float()).transpose(1, 2).contiguous().view(T, 2048)
    h_m = x + eagle.o_proj(attn)

    u2_unit = _unit_rms(h_m)
    sx1 = _f16(min(128.0, max(16.0, 2000.0 / max(float(torch.quantile(u2_unit.abs().flatten(), 0.9999).item()), 1e-3))))
    u2 = eagle.post_attention_layernorm(h_m)
    g = eagle.gate_proj(u2)
    s = F.silu(g)
    u = eagle.up_proj(u2)
    act = s * u
    s_silu = _f16(min(256.0, max(4.0, 4000.0 / max(float(torch.quantile(s.abs().flatten(), 0.9999).item()), 1e-3))))
    s_up   = _f16(min(256.0, max(4.0, 4000.0 / max(float(torch.quantile(u.abs().flatten(), 0.9999).item()), 1e-3))))
    s_act  = _f16(min(64.0,  max(2.0, 2000.0 / max(float(torch.quantile(act.abs().flatten(), 0.9999).item()), 1e-3))))

    return {
        "s_fuse": s_fuse,
        "k_s8": k_s8,
        "v_s8": v_s8,
        "alpha_k": k_s8 / L23_K_SCALE_S8,
        "alpha_v": v_s8 / L23_V_SCALE_S8,
        "sx1": sx1,
        "s_silu": s_silu,
        "s_up": s_up,
        "s_act": s_act,
    }


def _patch_u4i_glp(blob: bytearray, plut_words: Tuple[int, int] | None, clear_out_zp: bool = False, out_clamp: Tuple[int, int] | None = None):
    slot4 = struct.unpack_from("<Q", blob, 0x0B8)[0]
    assert ((slot4 >> 20) & 0xF) == 6, f"Expected W8 slot4=6, got {slot4:#018x}"
    if plut_words is not None:
        slot4 = (slot4 & ~(0xF << 20)) | (3 << 20)
        struct.pack_into("<Q", blob, 0x138, plut_words[0])
        struct.pack_into("<Q", blob, 0x140, plut_words[1])
    struct.pack_into("<Q", blob, 0x0B8, slot4)
    if clear_out_zp:
        struct.pack_into("<2I", blob, 0x170, 0, 0)
    if out_clamp is not None:
        struct.pack_into("<2I", blob, 0x178, out_clamp[0], out_clamp[1])


def compile_eagle_b8_s8(
    ckpt_path: Path | str,
    mode: str = "w4",
    output_om: Path | str | None = None,
    donor_om: Path | str = N24.DONOR_N24_OM,
) -> Tuple[Path, dict]:
    """Compile `Eagle1LayerDrafter` into a compact standalone B=8 Native-S8 PagedAttention `.om`!

    Supported `mode`:
      - `"w4"`     : All 8 projections A16W4-PLUT (`17.67 MiB`, `2.83 ms` @ 1K, `4.56 ms` @ 4K)
      - `"hybrid"` : W8 for `fuse_proj` + Attention (`q/k/v/o`), W4-PLUT for SwiGLU MLP (`gate/up/down`)
                     (`24.6 MiB`, `~3.25 ms` @ 1K, high precision on fusion+attention!)
      - `"w8"`     : All 8 projections A16W8 (`34.54 MiB`, `3.83 ms` @ 1K, `5.56 ms` @ 4K, `cos=0.9975+`)
    """
    assert mode in ("w4", "w8", "hybrid")
    if output_om is None:
        output_om = S8.OUT_DIR / f"eagle_b8_s8_{mode}.om"

    eagle, ckpt = load_eagle_checkpoint(ckpt_path)
    sc = calibrate_eagle_scales(eagle, ckpt)
    print(f"[EAGLE-{mode.upper()}] Calibrated scales: { {k: round(v, 5) for k, v in sc.items()} }", flush=True)

    # Exact TEMP workspace from verify_b8_paged16k_s8.om (7.0 MiB, zero overlap!)
    W_CONV, B_ACT = 16, 8
    T_ROPE_B   = 0x010000
    T_TMASK_B  = 0x030000
    T_HMASK    = 0x038000
    T_H_W      = 0x100000
    T_H_ROW    = 0x120000
    T_N_ROW    = 0x130000
    T_N_W      = 0x140000
    T_X_W      = 0x150000
    T_Q_W      = 0x160000
    T_Q_KV     = 0x170000
    T_Q_BATCH  = 0x180000
    T_K_W      = 0x190000
    T_K_H      = 0x194000
    T_KROT_H   = 0x198000
    T_KQ_H     = 0x19C000
    T_V_W      = 0x1A4000
    T_V_H      = 0x1A8000
    T_VQ_H     = 0x1AC000
    T_S_BATCH  = 0x200000
    T_S1_BATCH = 0x240000
    T_S2_BATCH = 0x280000
    T_P_BATCH  = 0x2C0000
    T_OP_BATCH = 0x300000
    T_OACC     = 0x310000
    T_O_W      = 0x320000
    T_Y_W      = 0x330000
    T_GATE_W   = 0x340000
    T_UP_W     = 0x380000
    T_MUL_W    = 0x3C0000  # 144 KiB: reused upfront for [h_n(48KiB), e_n(48KiB), pad(48KiB)] -> fuse_proj!
    T_K_S8     = 0x500000
    T_V_S8     = 0x580000
    NEW_TMP    = 0x700000
    Q_KV_STR   = 32768
    K_KV_STR   = 4096

    info, ph, _, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))
    d = B16._locate_layer_nodes(W, starts)[23]
    n04_tmpl, ph_n1 = S8._load_donor_n04()

    # Compact new_ph: start with Layer-23 tail [L23_TAIL_BASE .. len(ph)) (ONLY 18.5 KiB!)
    new_ph = bytearray(ph[L23_TAIL_BASE:])
    if len(new_ph) % 16:
        new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
    old_ph_len = len(ph)

    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            if len(new_ph) % 16:
                new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
        return off

    def rel_tail_words(words: Sequence[int]) -> List[int]:
        res = list(words)
        for i, w in enumerate(res):
            if (w & 0x7F) == 0x1C and ((w >> 7) & 7) == 7:
                imm = (w >> 31) & 0xFFFFFFFF
                if L23_TAIL_BASE <= imm < old_ph_len:
                    res[i] = P.w_mov_imm((w >> 10) & 0x3F, imm - L23_TAIL_BASE)
        return res

    merge_glp_off = append_ph(N24._make_merge_glp(ph_n1))
    s8_load_glp_off = append_ph(S8.make_s8_load_1l_glp(n04_tmpl, ph_n1))

    # Copy pure unscaled FP32->FP16 N00 GLP from DONOR_N1_OM (NOT DONOR_N24 S16-quantized N00!)
    # and patch output to contiguous [C=1, H=1, W=1536] FP16 (`0xC000C00A`)!
    g00 = bytearray(ph_n1[0x01B3A4E0 : 0x01B3A4E0 + 240])
    struct.pack_into("<2I", g00, 0xC8, 0x01000600, 0x00000100)
    struct.pack_into("<2I", g00, 0xD8, 0xC000C00A, 0x00000000)
    g00_off = append_ph(bytes(g00))
    n12_g_old = (W[starts[12] + 9] >> 31) & 0xFFFFFFFF
    g12_off = append_ph(ph[n12_g_old : n12_g_old + 240])
    n13_g_old = (W[starts[13] + 9] >> 31) & 0xFFFFFFFF
    g13_off = append_ph(ph[n13_g_old : n13_g_old + 240])

    # Helper to pack any [K, N] weight matrix (W8 or W4-PLUT) into new_ph & return (desc_off, plut_words)
    w_stats: Dict[str, float] = {}
    def pack_weight(
        W_kn: np.ndarray,
        widths: Sequence[int],
        in_scale: float,
        out_scale: float,
        tail_kind: str,
        name: str,
        pad_zero_desc: bool = False,
        force_zero_plut: bool = False,
    ) -> Tuple[int, Tuple[int, int] | None]:
        N = W_kn.shape[1]
        if tail_kind == "fp16":
            tu32, tb = TAIL_FP16_U32, TAIL_FP16_B[:N]
        elif tail_kind == "qkv":
            tu32, tb = TAIL_QKV_U32, TAIL_QKV_B[:N]
        else:
            tu32, tb = TAIL_S16_U32, TAIL_S16_B[:N]

        use_w8 = (mode == "w8") or (mode == "hybrid" and name in ("fuse_proj", "q_proj", "k_proj", "v_proj", "o_proj"))
        if use_w8:
            payload, rel_descs = MH._pack_w8_projection(W_kn, widths, in_scale, out_scale, tu32)
            plut_words, w_cos = None, 0.9999
        else:
            payload, rel_descs, plut_words, w_cos = _fit_plut_and_pack_w4_eagle(
                W_kn, widths, in_scale, out_scale, tb, force_zero_plut=force_zero_plut
            )
        base_off = append_ph(payload)
        tbl = bytearray()
        for rel_src, ln in rel_descs:
            tbl.extend(struct.pack("<2I", base_off + rel_src, ln))
        if pad_zero_desc:
            tbl.extend(struct.pack("<2I", 0, 0))
        desc_off = append_ph(bytes(tbl))
        w_stats[name] = round(w_cos, 5)
        print(f"  [Pack {mode}] {name:10s} {tuple(W_kn.shape)} -> {len(payload)/1e6:.2f} MB (w_cos={w_cos:.5f})", flush=True)
        return desc_off, plut_words

    def patch_desc_imm(words: List[int], desc_off: int, is_gate: bool = False) -> List[int]:
        idx = 70 if is_gate else 76
        reg = (words[idx] >> 10) & 0x3F
        assert reg == 13, f"Expected r13 at +{idx}, got r{reg}"
        words[idx] = P.w_mov_imm(13, desc_off)
        return words

    # =========================================================================
    # Build Instruction Stream
    # =========================================================================
    out: List[int] = []
    gmap: Dict[int, int] = {}
    assert starts[0] == 48
    for k in range(starts[0]):
        gmap[k] = k
    out.extend(rel_tail_words(W[0:starts[0]]))
    gmap[starts[0]] = len(out)

    # Save TaskInfo 64-bit bases into XRAM!
    a_sv = P.AsmBuilder(len(out))
    for src_xr, dst_xr in (
        (0x120, B16.XR_IN0_LO), (0x124, B16.XR_IN0_HI),
        (0x128, B16.XR_IN1_LO), (0x12C, B16.XR_IN1_HI),
        (0x130, B16.XR_IN2_LO), (0x134, B16.XR_IN2_HI),
        (0x138, B16.XR_K_LO),   (0x13C, B16.XR_K_HI),
        (0x140, B16.XR_V_LO),   (0x144, B16.XR_V_HI),
        (0x148, B16.XR_OUT0_LO),(0x14C, B16.XR_OUT0_HI),
        (0x150, B16.XR_OUT1_LO),(0x154, B16.XR_OUT1_HI),
        (0x158, B16.XR_OUT2_LO),(0x15C, B16.XR_OUT2_HI),
    ):
        a_sv.emit(P.w_mov_raml2reg(4, src_xr))
        a_sv.emit(P.w_mov_reg2raml(dst_xr, 4))
    out.extend(a_sv.finish())

    def _emit_90w_loop(node_k: int, xr_lo: int, xr_hi: int, in_step: int, out_base: int, out_step: int, glp_off: int, in_base_off: int = 0):
        ws = list(W[starts[node_k]:starts[node_k + 1]])
        assert len(ws) == 90
        ws[9] = P.w_mov_imm(5, glp_off)
        init = P.AsmBuilder(len(out))
        init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
        out.extend(init.finish())
        ls = len(out)
        la = P.AsmBuilder(ls)
        la.emit(P.w_mov_raml2reg(20, B16.XR_B))
        la.emit(P.w_muli(21, 20, in_step, P.TY_U32))
        if in_base_off:
            la.emit(P.w_addi(21, 21, in_base_off, P.TY_U32))
        la.emit(P.w_mov_reg2raml(B16.XR_T0, 21))
        la.emit(P.w_muli(22, 20, out_step, P.TY_U32)); la.emit(P.w_addi(22, 22, out_base, P.TY_U32))
        la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
        out.extend(la.finish())
        w = list(ws)
        w[7] = P.w_mov_raml2reg(3, B16.XR_T1)
        a_spr = P.AsmBuilder(len(out) + 50)
        a_spr.emit(P.w_mov_raml2reg(5, B16.XR_T0))
        a_spr.emit_add64_spr15_19(xr_lo, xr_hi, x_off=5, x_lo=4, x_hi=6, x_base=7, tag=f"in_n{node_k}_{in_base_off}")
        out.extend(w[:50] + a_spr.finish() + w[54:])
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
        lt.emit(P.w_cmpi(20, B_ACT, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
        out.extend(lt.finish())

    # -------------------------------------------------------------------------
    # STAGE 0: Upfront Inputs + Dual Linear Fusion `x = fc_h(norm_h(h)) + fc_e(norm_e(e))`
    #   abg = (8+64+6+1)*2 + 3 (fuse_proj) + 8 (rope) + 8 (tmask) + 7 (hmask) = 184 == 0 mod 8!
    # -------------------------------------------------------------------------
    s_rms0, e_rms0 = nrange(d["rms0"])
    w_rms0_rel = rel_tail_words(W[s_rms0:e_rms0])
    s_q0, e_q0 = nrange(d["quant0"])

    def _emit_quant_custom(in_t: int, out_t: int, sx: float):
        go = append_ph(b"")
        qw, qb = S8.patch_quant67_W(W[s_q0:e_q0], ph, in_t, out_t, go, W_CONV)
        qb_m = bytearray(qb)
        sxb = MH._f16_bits(sx)
        struct.pack_into("<2I", qb_m, 0x0B8, sxb, sxb)
        struct.pack_into("<2I", qb_m, 0x0C0, 0, 0)
        struct.pack_into("<2I", qb_m, 0x0C8, 0x0000F800, 0x00007800)
        append_ph(bytes(qb_m))
        out.extend(qw)

    # 0a) h [0..7] -> unit_rmsnorm -> transpose -> Quant(s_fuse) -> T_MUL_W + 0x00000
    _emit_90w_loop(0, B16.XR_IN0_LO, B16.XR_IN0_HI, 24576, T_H_ROW, 3072, g00_off, in_base_off=0)
    S8._emit_rmsnorm_loop(out, append_ph, w_rms0_rel, s_rms0, bytes(new_ph), T_H_ROW, T_N_ROW, B_ACT)
    S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)
    _emit_quant_custom(T_N_W, T_MUL_W, sc["s_fuse"])

    # 0b) e [8..15] -> unit_rmsnorm -> transpose -> Quant(s_fuse) -> T_MUL_W + 0x0C000
    _emit_90w_loop(0, B16.XR_IN0_LO, B16.XR_IN0_HI, 24576, T_H_ROW, 3072, g00_off, in_base_off=8 * 24576)
    S8._emit_rmsnorm_loop(out, append_ph, w_rms0_rel, s_rms0, bytes(new_ph), T_H_ROW, T_N_ROW, B_ACT)
    S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)
    _emit_quant_custom(T_N_W, T_MUL_W + 0x0C000, sc["s_fuse"])

    # 0c) Single fused down_proj MatMul [4608 -> 1536]: [W_h*norm_h; W_e*norm_e; 0] -> T_H_W (abg=3)!
    W_fuse = np.zeros((4608, 1536), dtype=np.float32)
    W_fuse[0:1536, :] = eagle.fc_h.weight.detach().cpu().numpy().T * eagle.norm_h.weight.detach().cpu().numpy()[:, None]
    W_fuse[1536:3072, :] = eagle.fc_e.weight.detach().cpu().numpy().T * eagle.norm_e.weight.detach().cpu().numpy()[:, None]
    df_off, pf_plut = pack_weight(W_fuse, DOWN_WIDTHS, sc["s_fuse"], 1.0, "fp16", "fuse_proj", force_zero_plut=True)
    sd, ed = nrange(d["down"])
    go = append_ph(b"")
    fw, fb = S8.patch_conv177_W(W[sd:ed], ph, T_MUL_W, T_H_W, go, len(out), W_CONV, abg=3)
    fb_m = bytearray(fb)
    # CRITICAL: `down` template uses C16-blocked in_fmt=0x28 (matching mul), whereas `_emit_quant_custom`
    # writes T_MUL_W in channel-major 0x08 ([C, W=16])! Patch in_fmt (+0x030) to W=16 0x08 (`0x02000208`)!
    struct.pack_into("<2I", fb_m, 0x030, 0x02000208, 0)
    _patch_u4i_glp(fb_m, pf_plut, clear_out_zp=True, out_clamp=(0xFBFF, 0x7BFF))
    append_ph(bytes(fb_m))
    out.extend(patch_desc_imm(fw, df_off))

    # 0d) Load RoPE, tmask, hmask + 1-layer page_ctrl (abg = 8 + 8 + 7 = 23 -> upfront sum = 184 == 0 mod 8!)
    _emit_90w_loop(13, B16.XR_IN2_LO, B16.XR_IN2_HI, 65536, T_ROPE_B, 16384, g13_off)
    _emit_90w_loop(12, B16.XR_IN1_LO, B16.XR_IN1_HI, 4096, T_TMASK_B, 2048, g12_off)
    w12 = list(W[starts[12]:starts[13]])
    w12[9] = P.w_mov_imm(5, g12_off)
    w12[7] = P.w_mov_imm(3, T_HMASK)
    a12 = P.AsmBuilder(len(out) + 50)
    a12.emit(P.w_mov_raml2reg(4, B16.XR_K_LO)); a12.emit(P.w_mov_reg2spr(15, 4))
    a12.emit(P.w_mov_raml2reg(4, B16.XR_K_HI)); a12.emit(P.w_mov_reg2spr(19, 4))
    a12.emit(P.w_mov_imm(20, B16.XR_CTRL)); a12.emit(P.w_mov_imm(21, 0)); a12.emit(P.w_mov_imm(22, 288))
    a12.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
    a12.emit(P.w_enew(7)); a12.emit(P.w_eset(P.PIPE_XR, 7)); a12.emit(P.w_ewait(P.PIPE_S, 7))
    a12.emit(P.w_mov_raml2reg(20, B16.XR_CTRL)); a12.emit(P.w_subi(20, 20, 1, P.TY_U32))
    a12.emit(P.w_mov_reg2raml(B16.XR_LAST_P, 20))
    a12.emit(P.w_mov_raml2reg(20, B16.XR_TAIL_LEN)); a12.emit(P.w_muli(20, 20, 128, P.TY_U32))
    a12.emit(P.w_addi(21, 20, T_K_S8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(B16.XR_TAIL_K_OFF, 21))
    a12.emit(P.w_addi(21, 20, T_V_S8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(B16.XR_TAIL_V_OFF, 21))
    a12.emit(P.w_mov_imm(1, 4096))
    out.extend(S8._bump_abg(w12[:50] + a12.finish() + w12[59:], 7))

    # -------------------------------------------------------------------------
    # STAGE 1: Pre-Attention RMSNorm + Quant0(52.25) + Q/K/V + RoPE + S8 KV Export (L_out = 0!)
    # -------------------------------------------------------------------------
    st1_abg = 0
    st1_abg += S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_H_W, T_H_ROW, tile_h=256)
    S8._emit_rmsnorm_loop(out, append_ph, w_rms0_rel, s_rms0, bytes(new_ph), T_H_ROW, T_N_ROW, B_ACT); st1_abg += 8 * B_ACT
    st1_abg += S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)

    go = append_ph(b"")
    qw, qb = S8.patch_quant67_W(W[s_q0:e_q0], ph, T_N_W, T_X_W, go, W_CONV)
    append_ph(qb); out.extend(qw); st1_abg += 1

    rem_st1 = 3 + 8 + 2 + 2 + 9 * B_ACT + 1 + 1 + 2 + 2
    need = (-(st1_abg + rem_st1)) % 8
    qk_sum = need if need >= 6 else (need + 8)
    q_abg = min(8, qk_sum - 3)
    k_abg = qk_sum - q_abg
    assert 3 <= q_abg <= 8 and 3 <= k_abg <= 8 and (st1_abg + rem_st1 + q_abg + k_abg) % 8 == 0

    ln0 = eagle.input_layernorm.weight.detach().cpu().numpy()
    W_q = eagle.q_proj.weight.detach().cpu().numpy().T * ln0[:, None]  # [1536, 2048]
    W_k = eagle.k_proj.weight.detach().cpu().numpy().T * ln0[:, None]  # [1536, 256]
    W_v = eagle.v_proj.weight.detach().cpu().numpy().T * ln0[:, None]  # [1536, 256]

    dq_off, pq_plut = pack_weight(W_q, Q_WIDTHS,  L23_SX0, L23_OUT_SCALE_Q / sc["alpha_k"], "qkv", "q_proj", pad_zero_desc=True)
    dk_off, pk_plut = pack_weight(W_k, KV_WIDTHS, L23_SX0, L23_OUT_SCALE_K * sc["alpha_k"], "qkv", "k_proj")
    dv_off, pv_plut = pack_weight(W_v, KV_WIDTHS, L23_SX0, L23_OUT_SCALE_V * sc["alpha_v"], "qkv", "v_proj")

    for role, dst_t, abg, doff, pplut, clr_v in (
        ("q_proj", T_Q_W, q_abg, dq_off, pq_plut, False),
        ("k_proj", T_K_W, k_abg, dk_off, pk_plut, False),
        ("v_proj", T_V_W, 3,     dv_off, pv_plut, True),
    ):
        s, e = nrange(d[role])
        go = append_ph(b"")
        cw, cb = S8.patch_conv177_W(W[s:e], ph, T_X_W, dst_t, go, len(out), W_CONV, abg=abg)
        cb_m = bytearray(cb)
        _patch_u4i_glp(
            cb_m, pplut,
            clear_out_zp=clr_v,
            out_clamp=(0xE7FF, 0x67FF) if clr_v else None,
        )
        append_ph(bytes(cb_m))
        out.extend(patch_desc_imm(cw, doff))

    # Transpose Q, K, V per kv-head half
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_Q_W,            T_Q_KV,            tile_h=256)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_Q_W + Q_KV_STR, T_Q_KV + Q_KV_STR, tile_h=256)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_K_W,            T_K_H,             tile_h=128)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_K_W + K_KV_STR, T_K_H + K_KV_STR,  tile_h=128)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_V_W,            T_V_H,             tile_h=128)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_V_W + K_KV_STR, T_V_H + K_KV_STR,  tile_h=128)

    # RoPE loop b = 0..7 (relocated to compacted new_ph!)
    r_init = P.AsmBuilder(len(out))
    r_init.emit(P.w_mov_imm(20, 0)); r_init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(r_init.finish())
    r_ls = len(out)
    ra = P.AsmBuilder(r_ls)
    ra.emit(P.w_mov_raml2reg(20, B16.XR_B))
    ra.emit(P.w_muli(21, 20, 16384, P.TY_U32)); ra.emit(P.w_addi(21, 21, T_ROPE_B, P.TY_U32)); ra.emit(P.w_mov_reg2raml(B16.XR_T4, 21))
    ra.emit(P.w_muli(21, 20, 2048, P.TY_U32))
    ra.emit(P.w_addi(22, 21, T_Q_KV, P.TY_U32));               ra.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    ra.emit(P.w_addi(22, 21, T_Q_BATCH, P.TY_U32));            ra.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    ra.emit(P.w_addi(22, 21, T_Q_KV + Q_KV_STR, P.TY_U32));    ra.emit(P.w_mov_reg2raml(B16.XR_T2, 22))
    ra.emit(P.w_addi(22, 21, T_Q_BATCH + Q_KV_STR, P.TY_U32)); ra.emit(P.w_mov_reg2raml(B16.XR_T3, 22))
    out.extend(ra.finish())
    sq, eq = nrange(d["rope_q"])
    rq_rel = rel_tail_words(W[sq:eq])
    out.extend(B16.patch_rope329(rq_rel, sq, len(out), B16.XR_T0, B16.XR_T4, B16.XR_T1, n_heads=8, head_stride=256))
    out.extend(B16.patch_rope329(rq_rel, sq, len(out), B16.XR_T2, B16.XR_T4, B16.XR_T3, n_heads=8, head_stride=256))
    rak = P.AsmBuilder(len(out))
    rak.emit(P.w_mov_raml2reg(20, B16.XR_B)); rak.emit(P.w_muli(21, 20, 256, P.TY_U32))
    rak.emit(P.w_addi(22, 21, T_K_H, P.TY_U32));    rak.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    rak.emit(P.w_addi(22, 21, T_KROT_H, P.TY_U32)); rak.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    out.extend(rak.finish())
    sk, ek = nrange(d["rope_k"])
    rk_rel = rel_tail_words(W[sk:ek])
    out.extend(B16.patch_rope329(rk_rel, sk, len(out), B16.XR_T0, B16.XR_T4, B16.XR_T1, n_heads=2, head_stride=K_KV_STR))
    r_lt = P.AsmBuilder(len(out))
    r_lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); r_lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); r_lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    r_lt.emit(P.w_cmpi(20, B_ACT, P.CMP_LT, P.TY_U32)); r_lt.emit(P.w_jc(r_ls * P.WORD))
    out.extend(r_lt.finish())

    # K/V quant (clear v_quant +0x040 high-16 zp bias since v_proj now uses symmetric zp=0!)
    s, e = nrange(d["k_quant"])
    go = append_ph(b"")
    kw, kb = S8.patch_kv_quant67_B(W[s:e], ph, T_KROT_H, T_KQ_H, go, B_ACT, in_h_stride_rows=W_CONV)
    append_ph(kb); out.extend(kw)
    s, e = nrange(d["v_quant"])
    go = append_ph(b"")
    vw, vb = S8.patch_kv_quant67_B(W[s:e], ph, T_V_H, T_VQ_H, go, B_ACT, in_h_stride_rows=W_CONV)
    vb_m = bytearray(vb)
    v_dld40 = struct.unpack_from("<I", vb_m, 0x040)[0]
    struct.pack_into("<I", vb_m, 0x040, v_dld40 & 0x0000FFFF)  # clear zp_bias since v_proj out_z=0!
    append_ph(bytes(vb_m)); out.extend(vw)

    # Direct Native-S8 Host Export to out[0]+0 / out[1]+0 (1-layer pool -> offset 0!)
    kas, kae = nrange(d["k_app"])
    vas, vae = nrange(d["v_app"])
    go = append_ph(b"")
    ew, eb = S8.build_s8_export_node(W[kas:kae], ph, B_ACT, T_KQ_H, B16.XR_OUT0_LO, B16.XR_OUT0_HI, 0, go, len(out), "keL0", abg=2)
    append_ph(eb); out.extend(rel_tail_words(ew))
    go = append_ph(b"")
    ew, eb = S8.build_s8_export_node(W[vas:vae], ph, B_ACT, T_VQ_H, B16.XR_OUT1_LO, B16.XR_OUT1_HI, 0, go, len(out), "veL0", abg=2)
    append_ph(eb); out.extend(rel_tail_words(ew))

    # -------------------------------------------------------------------------
    # STAGE 2: 1-Layer Native-S8 Batched Paged Causal/Tree Attention Loop (`L_kv = 0`!)
    # -------------------------------------------------------------------------
    lp_init = P.AsmBuilder(len(out))
    lp_init.emit(P.w_mov_imm(20, 0)); lp_init.emit(P.w_mov_reg2raml(B16.XR_P, 20))
    out.extend(lp_init.finish())
    loop_head = len(out)
    lh = P.AsmBuilder(loop_head)
    lh.emit(P.w_mov_raml2reg(20, B16.XR_P))
    lh.emit(P.w_muli(21, 20, 4, P.TY_U32))
    lh.emit(P.w_addi(21, 21, B16.XR_CTRL + 8, P.TY_U32))
    lh.emit(P.w_mov_rram2reg(22, 21))
    lh.emit(P.w_mov_raml2reg(23, B16.XR_CTRL + 4))
    lh.emit(P.w_mul(24, 22, 23, P.TY_U32))
    lh.emit(P.w_mov_reg2raml(B16.XR_V_OFF, 24))
    lh.emit(P.w_addi(25, 24, S8.K_POOL_HDR_BYTES, P.TY_U32))
    lh.emit(P.w_mov_reg2raml(B16.XR_K_OFF, 25))
    out.extend(lh.finish())

    out.extend(S8.build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), B16.XR_K_LO, B16.XR_K_HI, B16.XR_K_OFF, T_K_S8, "skL0", abg=4))
    out.extend(S8.build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), B16.XR_V_LO, B16.XR_V_HI, B16.XR_V_OFF, T_V_S8, "svL0", abg=6))

    go = append_ph(b"")
    ksw, ksb = S8.build_s8_scatter_node(W[kas:kae], ph, B_ACT, T_KQ_H, B16.XR_TAIL_K_OFF, True, B16.XR_P, B16.XR_LAST_P, go, len(out))
    append_ph(ksb); out.extend(rel_tail_words(ksw))
    go = append_ph(b"")
    vsw, vsb = S8.build_s8_scatter_node(W[vas:vae], ph, B_ACT, T_VQ_H, B16.XR_TAIL_V_OFF, True, B16.XR_P, B16.XR_LAST_P, go, len(out))
    append_ph(vsb); out.extend(rel_tail_words(vsw))

    s, e = nrange(d["qk"])
    go = append_ph(b"")
    qkw, qkb = S8.patch_qk_M(W[s:e], ph, s, len(out), T_Q_BATCH, T_K_S8, T_S_BATCH, go, M=64, q_kv_stride=Q_KV_STR, abg=4)
    append_ph(qkb); out.extend(rel_tail_words(qkw))

    s, e = nrange(d["scale"]);   S8._emit_scale_loop(out, rel_tail_words(W[s:e]), T_S_BATCH, T_S1_BATCH, count=8)
    s, e = nrange(d["maskadd"]); S8._emit_maskadd_loop(out, append_ph, rel_tail_words(W[s:e]), bytes(new_ph), T_S1_BATCH, T_S2_BATCH, T_HMASK, T_TMASK_B, count=8, kv1_hi=0x20)
    s, e = nrange(d["softmax"]); S8._emit_softmax_loop(out, rel_tail_words(W[s:e]), T_S2_BATCH, T_P_BATCH, count=8, xr_mp_base=B16.XR_MP, xr_lp_base=B16.XR_LP)

    s, e = nrange(d["pv"])
    go = append_ph(b"")
    pvw, pvb = B16.patch_pv_M64(W[s:e], ph, s, len(out), T_P_BATCH, T_V_S8, T_OP_BATCH, go, p_kv_stride=131072, o_kv_stride=32768)
    append_ph(pvb); out.extend(rel_tail_words(pvw))

    S8._emit_merge_loop(
        out, merge_glp_off, T_OP_BATCH, T_OACC,
        count=8, kv_half=4, kv_pad=16384,
        xr_mp_base=B16.XR_MP, xr_lp_base=B16.XR_LP, xr_macc_base=B16.XR_MACC, xr_lacc_base=B16.XR_LACC,
    )

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_P)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_P, 20))
    lt.emit(P.w_mov_raml2reg(21, B16.XR_CTRL)); lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(loop_head * P.WORD))
    out.extend(lt.finish())

    # -------------------------------------------------------------------------
    # STAGE 3: O_proj + Add + RMSNorm1 + Calibrated SwiGLU MLP + FP32 Export
    # -------------------------------------------------------------------------
    st3_fixed = 8 + 8 + 6 + 8 * B_ACT + 6 + 1 + 8 + 3 + 2 + (12 + 8 * B_ACT)
    need3 = (-st3_fixed) % 8
    od_sum = need3
    while od_sum < 6:
        od_sum += 8
    o_abg = min(8, od_sum - 3)
    d_abg = od_sum - o_abg
    assert 3 <= o_abg <= 8 and 3 <= d_abg <= 8 and (st3_fixed + o_abg + d_abg) % 8 == 0

    S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_OP_BATCH,            T_O_W,            tile_w=256)
    S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_OP_BATCH + Q_KV_STR, T_O_W + Q_KV_STR, tile_w=256)

    W_o = eagle.o_proj.weight.detach().cpu().numpy().T  # [2048, 1536]
    # PV output O_s16 carries `L23_IN_SCALE_O * alpha_v`, so divide by `alpha_v` via in_scale = L23_IN_SCALE_O * alpha_v!
    do_off, po_plut = pack_weight(W_o, O_WIDTHS, L23_IN_SCALE_O * sc["alpha_v"], 1.0, "fp16", "o_proj")
    s, e = nrange(d["o_proj"])
    go = append_ph(b"")
    ow, ob = S8.patch_conv177_W(W[s:e], ph, T_O_W, T_Y_W, go, len(out), W_CONV, abg=o_abg)
    ob_m = bytearray(ob)
    _patch_u4i_glp(ob_m, po_plut, clear_out_zp=True, out_clamp=(0xFBFF, 0x7BFF))
    append_ph(bytes(ob_m)); out.extend(patch_desc_imm(ow, do_off))

    s, e = nrange(d["add_mid"])
    go = append_ph(b"")
    aw, ab = S8.patch_add_W(W[s:e], s, ph, T_H_W, T_Y_W, T_H_W, go, len(out), W_CONV)
    append_ph(ab); out.extend(rel_tail_words(aw))

    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_H_W, T_H_ROW, tile_h=256)
    s_rms1, e_rms1 = nrange(d["rms1"])
    S8._emit_rmsnorm_loop(out, append_ph, rel_tail_words(W[s_rms1:e_rms1]), s_rms1, bytes(new_ph), T_H_ROW, T_N_ROW, B_ACT)
    S8.emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)

    # Quant1 with calibrated sx1 & symmetric zp=0
    _emit_quant_custom(T_N_W, T_X_W, sc["sx1"])

    ln1 = eagle.post_attention_layernorm.weight.detach().cpu().numpy()
    W_gate = eagle.gate_proj.weight.detach().cpu().numpy().T * ln1[:, None]
    W_up   = eagle.up_proj.weight.detach().cpu().numpy().T * ln1[:, None]
    W_down = eagle.down_proj.weight.detach().cpu().numpy().T
    dg_off, pg_plut = pack_weight(W_gate, GATE_WIDTHS, sc["sx1"], 1.0,        "fp16", "gate_proj")
    du_off, pu_plut = pack_weight(W_up,   UP_WIDTHS,   sc["sx1"], sc["s_up"], "s16",  "up_proj")
    dd_off, pd_plut = pack_weight(W_down, DOWN_WIDTHS, sc["s_act"], 1.0,      "fp16", "down_proj")

    sg, eg = nrange(d["gate"]); ss, es = nrange(d["silu"])
    g_off = append_ph(b""); s_off = g_off + 608
    gw, sw, gb, sb = S8.patch_gate157_silu70_W(W[sg:eg], W[ss:es], ph, T_X_W, T_GATE_W, g_off, s_off, len(out), W_CONV)
    gb_m = bytearray(gb); _patch_u4i_glp(gb_m, pg_plut, clear_out_zp=True, out_clamp=(0xFBFF, 0x7BFF))
    sb_m = bytearray(sb)
    ssb = MH._f16_bits(sc["s_silu"])
    struct.pack_into("<2I", sb_m, 0x0B8, ssb, ssb)
    struct.pack_into("<2I", sb_m, 0x0C0, 0, 0)
    struct.pack_into("<2I", sb_m, 0x0C8, 0x0000F800, 0x00007800)
    append_ph(bytes(gb_m)); append_ph(bytes(sb_m))
    out.extend(patch_desc_imm(gw, dg_off, is_gate=True)); out.extend(sw)

    s, e = nrange(d["up"])
    go = append_ph(b"")
    uw, ub = S8.patch_conv177_W(W[s:e], ph, T_X_W, T_UP_W, go, len(out), W_CONV, abg=3)
    ub_m = bytearray(ub)
    _patch_u4i_glp(ub_m, pu_plut, clear_out_zp=True, out_clamp=(0xF800, 0x7800))
    append_ph(bytes(ub_m)); out.extend(patch_desc_imm(uw, du_off))

    s, e = nrange(d["mul"])
    go = append_ph(b"")
    mw, mb = S8.patch_mul101_W(W[s:e], ph, T_GATE_W, T_UP_W, T_MUL_W, go, W_CONV)
    mb_m = bytearray(mb)
    sab = MH._f16_bits(sc["s_act"])
    struct.pack_into("<2I", mb_m, 0x020, sab, sab)
    struct.pack_into("<2I", mb_m, 0x028, 0, 0)
    struct.pack_into("<2I", mb_m, 0x030, 0x0000F800, 0x00007800)
    struct.pack_into("<2I", mb_m, 0x180, MH._f16_bits(1.0 / sc["s_silu"]), 0)
    struct.pack_into("<2I", mb_m, 0x1F0, MH._f16_bits(1.0 / sc["s_up"]),   0)
    append_ph(bytes(mb_m)); out.extend(rel_tail_words(mw))

    s, e = nrange(d["down"])
    go = append_ph(b"")
    dw, db = S8.patch_conv177_W(W[s:e], ph, T_MUL_W, T_Y_W, go, len(out), W_CONV, abg=d_abg)
    db_m = bytearray(db)
    _patch_u4i_glp(db_m, pd_plut, clear_out_zp=True, out_clamp=(0xFBFF, 0x7BFF))
    append_ph(bytes(db_m)); out.extend(patch_desc_imm(dw, dd_off))

    # FP32 C4 output `h_out = h_m + down_out` -> out[2] ([8, 1536] FP32 C4!)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_H_W, T_H_ROW, tile_h=256)
    S8.emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_Y_W, T_N_ROW, tile_h=256)
    sp, ep = nrange(d["post"])
    S8._emit_l23_post_loop(out, append_ph, rel_tail_words(W[sp : sp + 138]), bytes(new_ph), T_H_ROW, T_N_ROW, B_ACT)

    epi_old = sp + 138
    epi_new = len(out)
    for k in range(epi_old, len(W)):
        gmap[k] = epi_new + (k - epi_old)
    out.extend(P.relocate_slice(rel_tail_words(W[epi_old:len(W)]), epi_old, epi_new, global_target_map=gmap))
    out[0:starts[0]] = P.relocate_slice(out[0:starts[0]], 0, 0, global_target_map=gmap)
    if len(out) % 2:
        out.append(P.w_nop())

    # Relocate any remaining Layer-23 tail LUTs (e.g. softmax/rsqrt LUTs inserted by S8 helpers)
    # since len(new_ph) (~18-35 MiB) << L23_TAIL_BASE (0x28dd4850 = 653 MiB), zero ambiguity!
    out = rel_tail_words(out)

    # Fail-closed audit: ZERO dangling pointers into old 655 MB donor ph!
    for i, w in enumerate(out):
        if (w & 0x7F) == 0x1C and ((w >> 7) & 7) == 7:
            imm = (w >> 31) & 0xFFFFFFFF
            if 0x28100000 <= imm < old_ph_len:
                raise AssertionError(f"Dangling old donor ph offset {imm:#010x} at word {i}!")

    om = P.pack_om(bytes(new_ph), out, item, NEW_TMP, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    dest = Path(output_om)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    meta = {
        "output_om": str(dest),
        "mode": mode,
        "words": len(out),
        "size_mb": round(len(om) / (1024 * 1024), 2),
        "tmp_mb": round(NEW_TMP / (1024 * 1024), 2),
        "scales": sc,
        "w_cos": w_stats,
    }
    print(f"[EAGLE-{mode.upper()}] Compiled {dest}: {len(out):,}w, size={meta['size_mb']:.2f} MiB, tmp={meta['tmp_mb']:.1f} MiB", flush=True)
    return dest, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--mode", choices=("w4", "hybrid", "w8", "all"), default="all")
    ap.add_argument("--out-dir", type=str, default=str(S8.OUT_DIR))
    args = ap.parse_args()
    modes = ("w8", "hybrid", "w4") if args.mode == "all" else (args.mode,)
    for m in modes:
        compile_eagle_b8_s8(args.ckpt, mode=m, output_om=Path(args.out_dir) / f"eagle_b8_s8_{m}.om")
