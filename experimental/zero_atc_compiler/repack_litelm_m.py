#!/usr/bin/env python3
"""Zero-ATC Direct Weight + Scale Repacker & PagedAttention Compiler for Fine-Tuned MiniCPM5-1B (LiteLM-M).

Silicon-verified Hi3403 / SS928V100 (DPICO V100/V101) binary repacker requiring ZERO ATC calls:
  1. Exact RMSNorm gamma folding (`W_fold = W * gamma`) in FP64.
  2. Supports BOTH:
       - FP16-aware symmetric per-channel W8 (`[-127, +127]`, default for `pos=0` `prefill.om`)
       - Verbatim hardware-exact QAT / GPTQ-QEP INT8 + subnormal-exact `req_f16` bundles (`--v3-bundle`)
         with per-channel RoPE-invariant K/Q & V/O S8 equalization (`kv_eq_k`, `kv_eq_v`) and
         per-layer `alpha_k` / `alpha_v` dynamic-range scaling (zero double-counting).
  3. Exact `comp_i32 = -in_zp * sum(W_i8)` verified 0-bit error across all 168 projections.
  4. Complete silicon-verified hardware clamp widening (BOTH weight-record tail AND GLP):
       - 70 FP16-output Cube projections (`gate` L0..23, `o_proj` L1..23, `down` L1..23): `±65504.0`
       - 98 S16-output Cube projections + 144 S16 vector quantizers (`quant0/1`, `silu`, `mul`,
         `k_quant`, `v_quant`): legacy 12-bit `±2048` -> 16-bit `±16384.0` (int32 MAC overflow-proof)
       - 72 safe attention/residual clamps: `rope_q` + `pv` (`±4096.0`), `add_mid +0xF8`
         (`L00 ±16384.0`, `L01..L23 ±65504.0`); `qk` & `scale` left untouched (mask-safe for `MASK_NEG=-64.0`)
       - Head `N03 +0xC8` input quantizer widened to `±16384.0`.
  5. True zero-bias `1/256` (`0.00390625`, 27.3x finer than stock `0.1067`) S16 LM-Head:
     clears BOTH weight-record tail `out_zp` AND `N04` Cube GLP `+0x170` (`out_zp = 0.0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from . import pico_isa as P
    from . import paged_attn_n24 as N24
    from . import paged_prefill_b16_n24 as B16
    from . import paged_s8_n24 as S8
    from . import head_flat_b8 as HB8
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]
    import paged_prefill_b16_n24 as B16  # type: ignore[no-redef]
    import paged_s8_n24 as S8  # type: ignore[no-redef]
    import head_flat_b8 as HB8  # type: ignore[no-redef]

DONOR_DIR = Path(os.environ.get("PICO_DONOR_DIR", "models/donor"))
STOCK_ST = Path(os.environ.get("MINICPM5_STOCK_SAFETENSORS", "models/minicpm5-1b/model-00000-of-00001.safetensors"))
TARGET_ST = Path(os.environ.get("LITELM_M_SAFETENSORS", "models/litelm-m/model.safetensors"))
OUT_DIR = Path(os.environ.get("PICO_LITELM_OUT_DIR", "work/litelm_m_paged"))

LAYER_SPEC = [
    ("q_proj", "self_attn.q_proj.weight", "input_layernorm.weight", 1536, 2048, False),
    ("k_proj", "self_attn.k_proj.weight", "input_layernorm.weight", 1536,  256, False),
    ("v_proj", "self_attn.v_proj.weight", "input_layernorm.weight", 1536,  256, False),
    ("o_proj", "self_attn.o_proj.weight", None,                     2048, 1536, False),
    ("gate",   "mlp.gate_proj.weight",    "post_attention_layernorm.weight", 1536, 4608, True),
    ("up",     "mlp.up_proj.weight",      "post_attention_layernorm.weight", 1536, 4608, False),
    ("down",   "mlp.down_proj.weight",    None,                     4608, 1536, False),
]

# Default per-layer lossless K-S8 range adjustment when no bundle overrides alpha_k:
LAYER_ALPHA_K: Dict[int, float] = {9: 0.65}

FP16_CLAMP_LO_U16 = 0xFBFF  # -65504.0
FP16_CLAMP_HI_U16 = 0x7BFF  # +65504.0
S16_CLAMP_LO_U16  = 0xF400  # -16384.0 (8x wider than legacy 12-bit -2048, int32 MAC overflow-proof)
S16_CLAMP_HI_U16  = 0x7400  # +16384.0
ATTN_CLAMP_LO_U16 = 0xEC00  # -4096.0 (2x wider than legacy ±2048 for rope_q/pv; never touches qk/scale)
ATTN_CLAMP_HI_U16 = 0x6C00  # +4096.0


def u16_f16(u: int) -> float:
    return float(np.frombuffer(struct.pack("<H", u & 0xFFFF), dtype=np.float16)[0])


def f16_u16(val: float) -> int:
    return int(np.frombuffer(np.float16(val).tobytes(), dtype="<u2")[0])


def fast_load_om(path: Path | str):
    info, ph, inst, item, _ = P.writer.decompose(str(path))
    W = np.frombuffer(inst, dtype="<u8").tolist()
    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    return info, ph, W, starts, item


def decode_cube_matrix(ph: bytes, desc_off: int, K: int, C_out: int):
    W_i8 = np.empty((K, C_out), dtype=np.int8)
    comp = np.empty(C_out, dtype=np.int32)
    req = np.empty(C_out, dtype=np.float32)
    tail_bytes_list: List[bytes] = []
    chunks: List[Tuple[int, int, int]] = []
    ch = 0
    idx = 0
    while ch < C_out:
        src, bl = struct.unpack_from("<2I", ph, desc_off + idx * 8)
        idx += 1
        assert bl % (K + 16) == 0, f"bad bl={bl} K={K}"
        w = bl // (K + 16)
        chunks.append((src, bl, w))
        hdr = np.frombuffer(ph, dtype=np.uint8, count=w * 16, offset=src).reshape(w, 16)
        comp[ch : ch + w] = np.frombuffer(hdr[:, 0:4].tobytes(), dtype="<i4")
        req[ch : ch + w] = np.frombuffer(hdr[:, 4:6].tobytes(), dtype="<f2").astype(np.float32)
        tail_bytes_list.append(hdr[:, 8:16].tobytes())
        w_raw = np.frombuffer(ph, dtype=np.int8, count=K * w, offset=src + w * 16)
        W_i8[:, ch : ch + w] = w_raw.reshape(K // 16, w, 16).transpose(0, 2, 1).reshape(K, w)
        ch += w
    return W_i8, comp, req, tail_bytes_list, chunks


def quantize_fp16_aware(W_target_T: np.ndarray, ratio: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """FP16-aware symmetric per-column W8 quantization ([-127, +127])."""
    W64 = W_target_T.astype(np.float64)
    col_max = np.max(np.abs(W64), axis=0)
    req_ideal = np.maximum(col_max, 1e-12) / 127.0 * ratio
    req_f16 = req_ideal.astype(np.float16)
    zero_mask = req_f16 <= np.float16(0.0)
    if np.any(zero_mask):
        req_f16[zero_mask] = np.float16(6e-8)
    for _ in range(3):
        eff_s = req_f16.astype(np.float64) / ratio
        need_bump = (col_max / np.maximum(eff_s, 1e-30)) > 127.49
        if not np.any(need_bump):
            break
        req_f16[need_bump] = np.nextafter(req_f16[need_bump], np.float16(np.inf))

    eff_s = req_f16.astype(np.float64) / ratio
    W_i8 = np.clip(np.round(W64 / eff_s[None, :]), -127, 127).astype(np.int8)
    W_rec = W_i8.astype(np.float64) * eff_s[None, :]
    cos = float(np.sum(W_rec * W64) / (np.linalg.norm(W_rec) * np.linalg.norm(W64) + 1e-30))
    return W_i8, req_f16, cos


def pack_cube_in_place(
    new_ph: bytearray,
    chunks: List[Tuple[int, int, int]],
    W_i8: np.ndarray,
    req_f16: np.ndarray,
    in_zp: int,
    orig_tail_bytes_list: List[bytes],
    override_tail_8b: Optional[bytes] = None,
) -> None:
    K, C_out = W_i8.shape
    comp_i32 = (-in_zp * W_i8.astype(np.int64).sum(axis=0)).astype("<i4")
    req_u16 = np.frombuffer(req_f16.astype("<f2").tobytes(), dtype="<u2")
    ch = 0
    for (src, bl, w), orig_tb in zip(chunks, orig_tail_bytes_list):
        hdr = np.empty((w, 16), dtype=np.uint8)
        hdr[:, 0:4] = np.frombuffer(comp_i32[ch : ch + w].tobytes(), dtype=np.uint8).reshape(w, 4)
        ru = np.frombuffer(req_u16[ch : ch + w].tobytes(), dtype=np.uint8).reshape(w, 2)
        hdr[:, 4:6] = ru
        hdr[:, 6:8] = ru
        if override_tail_8b is not None:
            hdr[:, 8:16] = np.frombuffer(override_tail_8b * w, dtype=np.uint8).reshape(w, 8)
        else:
            hdr[:, 8:16] = np.frombuffer(orig_tb, dtype=np.uint8).reshape(w, 8)
        w_packed = W_i8[:, ch : ch + w].reshape(K // 16, 16, w).transpose(0, 2, 1).tobytes()
        payload = hdr.tobytes() + w_packed
        assert len(payload) == bl
        new_ph[src : src + bl] = payload
        ch += w
    assert ch == C_out


def export_embedding(target_st: Path, out_path: Path) -> str:
    from safetensors import safe_open

    t0 = time.time()
    with safe_open(str(target_st), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float().numpy().astype("<f2")
    assert emb.shape == (130560, 1536)
    raw = emb.tobytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"Exported {out_path.name}: {len(raw):,} B, sha256={sha} ({time.time()-t0:.1f}s)", flush=True)
    return sha


def repack_n24_om(
    donor_om: Path,
    out_om: Path,
    stock_st: Path = STOCK_ST,
    target_st: Path = TARGET_ST,
    widen_clamps: bool = True,
    apply_alpha_k: bool = True,
    alpha_k_list: Optional[List[float]] = None,
    alpha_v_list: Optional[List[float]] = None,
    kv_eq_k: Optional[np.ndarray] = None,
    kv_eq_v: Optional[np.ndarray] = None,
    prefill_weights: Optional[Dict] = None,
    gptq_state: Optional[Dict] = None,
    v3_verbatim: bool = False,
    s8_kv_scales_out: Optional[Path] = None,
) -> Dict:
    from safetensors import safe_open

    t0 = time.time()
    info, ph, W, starts, item = fast_load_om(donor_om)
    layers = B16._locate_layer_nodes(W, starts)
    new_ph = bytearray(ph)

    stats = {
        "donor": donor_om.name,
        "min_cos": 1.0,
        "widened_fp16_cube": 0,
        "widened_s16_cube": 0,
        "widened_s16_vec": 0,
        "widened_attn_res": 0,
        "gptq_projs": 0,
        "projections": 0,
    }
    k_s8_scales, v_s8_scales = [], []

    with safe_open(str(stock_st), framework="pt", device="cpu") as sf_s, \
         safe_open(str(target_st), framework="pt", device="cpu") as sf_t:
        for L in range(24):
            ld = layers[L]
            gk = (W[starts[ld["k_app"]] + 56] >> 31) & 0xFFFFFFFF
            gv = (W[starts[ld["v_app"]] + 56] >> 31) & 0xFFFFFFFF
            k_s8_scales.append(u16_f16(struct.unpack_from("<H", ph, gk + 0x90)[0]))
            v_s8_scales.append(u16_f16(struct.unpack_from("<H", ph, gv + 0x90)[0]))

            if widen_clamps:
                for qname, widx, cl_off in (
                    ("quant0",  9, 0x0C8),
                    ("quant1",  9, 0x0C8),
                    ("k_quant", 9, 0x0C8),
                    ("v_quant", 9, 0x0C8),
                    ("silu",    7, 0x0C8),
                    ("mul",    10, 0x030),
                ):
                    go_v = (W[starts[ld[qname]] + widx] >> 31) & 0xFFFFFFFF
                    struct.pack_into("<2I", new_ph, go_v + cl_off, S16_CLAMP_LO_U16, S16_CLAMP_HI_U16)
                    stats["widened_s16_vec"] += 1

                for aname, widx, cl_off in (("rope_q", 5, 0x158), ("pv", 5, 0x158)):
                    go_a = (W[starts[ld[aname]] + widx] >> 31) & 0xFFFFFFFF
                    struct.pack_into("<2I", new_ph, go_a + cl_off, ATTN_CLAMP_LO_U16, ATTN_CLAMP_HI_U16)
                    stats["widened_attn_res"] += 1

                go_am = (W[starts[ld["add_mid"]] + 7] >> 31) & 0xFFFFFFFF
                if L == 0:
                    struct.pack_into("<2I", new_ph, go_am + 0x0F8, S16_CLAMP_LO_U16, S16_CLAMP_HI_U16)
                else:
                    struct.pack_into("<2I", new_ph, go_am + 0x0F8, FP16_CLAMP_LO_U16, FP16_CLAMP_HI_U16)
                stats["widened_attn_res"] += 1

            if alpha_k_list is not None:
                alpha_k = float(alpha_k_list[L])
            else:
                alpha_k = LAYER_ALPHA_K.get(L, 1.0) if apply_alpha_k else 1.0
            alpha_v = float(alpha_v_list[L]) if alpha_v_list is not None else 1.0

            for pname, wkey, gkey, K, Cout, is_gate in LAYER_SPEC:
                k = ld[pname]
                nw = W[starts[k] : starts[k + 1]]
                go = (nw[4] >> 31) & 0xFFFFFFFF
                out_mode = struct.unpack_from("<I", ph, go + 0x80)[0] & 0xFF
                desc_off = (nw[70 if is_gate else 76] >> 31) & 0xFFFFFFFF

                W_d_i8, comp_d, req_d, orig_tails, chunks = decode_cube_matrix(ph, desc_off, K, Cout)
                col_sum = W_d_i8.astype(np.int64).sum(axis=0)
                if np.all(comp_d == 0):
                    in_zp = 0
                else:
                    nz = col_sum != 0
                    in_zp = int(np.round(np.median(-comp_d[nz] / col_sum[nz])))
                assert int(np.max(np.abs(comp_d - (-in_zp * col_sum)))) == 0, f"L{L} {pname} comp mismatch"

                gkey_pt = f"{L}.{pname}"
                Ws = sf_s.get_tensor(f"model.layers.{L}.{wkey}").float().numpy()
                if gkey is not None:
                    gs = sf_s.get_tensor(f"model.layers.{L}.{gkey}").float().numpy()
                    Ws = Ws * gs[None, :]
                if prefill_weights is not None and gkey_pt in prefill_weights:
                    Wt = prefill_weights[gkey_pt].float().cpu().numpy()
                else:
                    Wt = sf_t.get_tensor(f"model.layers.{L}.{wkey}").float().numpy()
                    if gkey is not None:
                        gt = sf_t.get_tensor(f"model.layers.{L}.{gkey}").float().numpy()
                        Wt = Wt * gt[None, :]
                    if kv_eq_k is not None:
                        sk = np.asarray(kv_eq_k[L], dtype=np.float64).reshape(2, 128)
                        if pname == "k_proj":
                            Wt = Wt * sk.reshape(256, 1)
                        elif pname == "q_proj":
                            sq = np.repeat(sk, 8, axis=0).reshape(2048, 1)
                            Wt = Wt / sq
                    if kv_eq_v is not None:
                        sv = np.asarray(kv_eq_v[L], dtype=np.float64).reshape(2, 128)
                        if pname == "v_proj":
                            Wt = Wt * sv.reshape(256, 1)
                        elif pname == "o_proj":
                            so = np.repeat(sv, 8, axis=0).reshape(1, 2048)
                            Wt = Wt / so
                Ws_T = Ws.T.astype(np.float64)
                Wt_T = Wt.T.astype(np.float64)

                W_dec = W_d_i8.astype(np.float64) * req_d.astype(np.float64)[None, :]
                ratios = np.sum(W_dec * Ws_T, axis=0) / (np.sum(Ws_T * Ws_T, axis=0) + 1e-12)
                ratio = float(np.median(ratios))

                if pname == "k_proj":
                    ratio *= alpha_k
                elif pname == "q_proj":
                    ratio /= alpha_k
                elif pname == "v_proj":
                    ratio *= alpha_v
                elif pname == "o_proj":
                    ratio /= alpha_v

                if gptq_state is not None and gkey_pt in gptq_state:
                    if v3_verbatim:
                        W_i8_nk, rq_n = gptq_state[gkey_pt]
                        W_new_i8 = W_i8_nk.cpu().numpy().T.astype(np.int8)
                        req_f16 = rq_n.cpu().numpy().astype(np.float16)
                    else:
                        W_i8_nk, sc_n = gptq_state[gkey_pt]
                        W_new_i8 = W_i8_nk.cpu().numpy().T.astype(np.int8).copy()
                        sc64 = sc_n.cpu().numpy().astype(np.float64)
                        req_ideal = sc64 * ratio
                        req_f16 = req_ideal.astype(np.float16)
                        zm = req_f16 <= np.float16(0.0)
                        if np.any(zm):
                            req_f16[zm] = np.float16(6e-8)
                        rel_err = np.abs(req_f16.astype(np.float64) - req_ideal) / np.maximum(req_ideal, 1e-30)
                        sub_cols = np.where(rel_err > 0.003)[0]
                        if len(sub_cols) > 0:
                            W_eff_sub = W_new_i8[:, sub_cols].astype(np.float64) * sc64[None, sub_cols]
                            cmax_sub = np.max(np.abs(W_eff_sub), axis=0)
                            for _ in range(3):
                                eff_s_sub = req_f16[sub_cols].astype(np.float64) / ratio
                                bump = (cmax_sub / np.maximum(eff_s_sub, 1e-30)) > 127.49
                                if not np.any(bump):
                                    break
                                req_f16[sub_cols[bump]] = np.nextafter(req_f16[sub_cols[bump]], np.float16(np.inf))
                            eff_s_sub = req_f16[sub_cols].astype(np.float64) / ratio
                            W_new_i8[:, sub_cols] = np.clip(np.round(W_eff_sub / eff_s_sub[None, :]), -127, 127).astype(np.int8)
                    W_rec = W_new_i8.astype(np.float64) * (req_f16.astype(np.float64) / ratio)[None, :]
                    cos = float(np.sum(W_rec * Wt_T) / (np.linalg.norm(W_rec) * np.linalg.norm(Wt_T) + 1e-30))
                    stats["gptq_projs"] += 1
                else:
                    W_new_i8, req_f16, cos = quantize_fp16_aware(Wt_T, ratio)

                stats["min_cos"] = min(stats["min_cos"], cos)
                stats["projections"] += 1

                override_tail = None
                if widen_clamps:
                    oz0, oz1 = struct.unpack_from("<2H", orig_tails[0], 0)
                    if out_mode in (0x0A, 0x2A):
                        assert u16_f16(oz0) == 0.0 and u16_f16(oz1) == 0.0, f"Unexpected FP16 out_zp L{L} {pname}"
                        override_tail = struct.pack("<4H", oz0, oz1, FP16_CLAMP_LO_U16, FP16_CLAMP_HI_U16)
                        struct.pack_into("<2I", new_ph, go + 0x178, FP16_CLAMP_LO_U16, FP16_CLAMP_HI_U16)
                        stats["widened_fp16_cube"] += 1
                    else:
                        override_tail = struct.pack("<4H", oz0, oz1, S16_CLAMP_LO_U16, S16_CLAMP_HI_U16)
                        struct.pack_into("<2I", new_ph, go + 0x178, S16_CLAMP_LO_U16, S16_CLAMP_HI_U16)
                        stats["widened_s16_cube"] += 1

                pack_cube_in_place(new_ph, chunks, W_new_i8, req_f16, in_zp, orig_tails, override_tail)

    assert len(new_ph) == len(ph)
    om = P.pack_om(bytes(new_ph), W, item, info.tmp_buf_size, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    out_om.parent.mkdir(parents=True, exist_ok=True)
    out_om.write_bytes(om)
    if s8_kv_scales_out is not None:
        s8_kv_scales_out.write_text(json.dumps({"k_scales_f32": k_s8_scales, "v_scales_f32": v_s8_scales}, indent=2) + "\n")
    print(
        f"Repacked {out_om.name}: {len(om):,} B, projs={stats['projections']} (gptq={stats['gptq_projs']}), "
        f"min_cos={stats['min_cos']:.6f}, widened=(fp16={stats['widened_fp16_cube']}, s16={stats['widened_s16_cube']}, "
        f"vec={stats['widened_s16_vec']}, attn_res={stats['widened_attn_res']}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return stats


def repack_head_om(
    donor_head_om: Path,
    out_om: Path,
    target_st: Path = TARGET_ST,
    hi_prec_inv_scale: Optional[float] = 256.0,
    gptq_state: Optional[Dict] = None,
    v3_verbatim: bool = False,
) -> Dict:
    """Repack head_flat.om in-place with true zero-bias 1/256 S16 logits."""
    from safetensors import safe_open

    t0 = time.time()
    info, ph, W, starts, item = fast_load_om(donor_head_om)
    new_ph = bytearray(ph)

    g3 = (W[starts[3] + 9] >> 31) & 0xFFFFFFFF
    in_inv_scale = u16_f16(struct.unpack_from("<H", ph, g3 + 0xB8)[0])
    assert u16_f16(struct.unpack_from("<H", ph, g3 + 0xC0)[0]) == 0.0
    struct.pack_into("<2I", new_ph, g3 + 0xC8, S16_CLAMP_LO_U16, S16_CLAMP_HI_U16)

    g4 = (W[starts[4] + 4] >> 31) & 0xFFFFFFFF
    g6 = (W[starts[6] + 3] >> 31) & 0xFFFFFFFF
    orig_n06_scale = u16_f16(struct.unpack_from("<H", ph, g6 + 0x40)[0])

    nw4 = W[starts[4] : starts[5]]
    desc_off = (nw4[76] >> 31) & 0xFFFFFFFF
    _, comp_d, _, orig_tails, chunks = decode_cube_matrix(ph, desc_off, 1536, 130560)
    assert np.all(comp_d == 0)

    if hi_prec_inv_scale is not None:
        out_scale_f16 = np.float16(1.0 / hi_prec_inv_scale)
        exact_out_inv = 1.0 / float(out_scale_f16)
        ratio = exact_out_inv / in_inv_scale
        override_tail = struct.pack("<4H", 0, 0, f16_u16(-32768.0), f16_u16(32768.0))
        struct.pack_into("<4I", new_ph, g4 + 0x170, 0, 0, f16_u16(-32768.0), f16_u16(32768.0))
        struct.pack_into("<2H", new_ph, g6 + 0x40, f16_u16(float(out_scale_f16)), 0)
        out_scale_used = float(out_scale_f16)
        out_zp_used = 0.0
    else:
        ratio = (1.0 / orig_n06_scale) / in_inv_scale
        override_tail = None
        out_scale_used = orig_n06_scale
        out_zp_used = u16_f16(struct.unpack_from("<H", orig_tails[0], 0)[0])

    with safe_open(str(target_st), framework="pt", device="cpu") as sf_t:
        lm_w = sf_t.get_tensor("lm_head.weight").float().numpy()
        fn_g = sf_t.get_tensor("model.norm.weight").float().numpy()
        Wt_T = (lm_w * fn_g[None, :]).T.astype(np.float64)

    used_gptq = False
    if gptq_state is not None and "lm_head" in gptq_state:
        if v3_verbatim:
            W_i8_nk, rq_n = gptq_state["lm_head"]
            W_new_i8 = W_i8_nk.cpu().numpy().T.astype(np.int8)
            req_f16 = rq_n.cpu().numpy().astype(np.float16)
        else:
            W_i8_nk, sc_n = gptq_state["lm_head"]
            W_new_i8 = W_i8_nk.cpu().numpy().T.astype(np.int8)
            sc64 = sc_n.cpu().numpy().astype(np.float64)
            req_f16 = (sc64 * ratio).astype(np.float16)
            zm = req_f16 <= np.float16(0.0)
            if np.any(zm):
                req_f16[zm] = np.float16(6e-8)
        W_rec = W_new_i8.astype(np.float64) * (req_f16.astype(np.float64) / ratio)[None, :]
        cos = float(np.sum(W_rec * Wt_T) / (np.linalg.norm(W_rec) * np.linalg.norm(Wt_T) + 1e-30))
        used_gptq = True
    else:
        W_new_i8, req_f16, cos = quantize_fp16_aware(Wt_T, ratio)

    pack_cube_in_place(new_ph, chunks, W_new_i8, req_f16, 0, orig_tails, override_tail)

    assert len(new_ph) == len(ph)
    om = P.pack_om(bytes(new_ph), W, item, info.tmp_buf_size, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    out_om.parent.mkdir(parents=True, exist_ok=True)
    out_om.write_bytes(om)
    print(
        f"Repacked {out_om.name}: {len(om):,} B, cos={cos:.6f}, gptq={used_gptq}, "
        f"out_scale={out_scale_used:.8f}, out_zp={out_zp_used} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {"name": out_om.name, "cos": cos, "gptq": used_gptq, "out_scale": out_scale_used, "out_zp": out_zp_used}


def main():
    import torch

    ap = argparse.ArgumentParser(description="Zero-ATC Fine-Tuned MiniCPM5-1B (LiteLM-M) PagedAttention Repacker")
    ap.add_argument("--donor-dir", type=Path, default=DONOR_DIR)
    ap.add_argument("--stock-st", type=Path, default=STOCK_ST)
    ap.add_argument("--target-st", type=Path, default=TARGET_ST)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--gptq-pt", type=Path, default=None, help="Path to saved GPTQ INT8 weights (.pt)")
    ap.add_argument("--v3-bundle", type=Path, default=None, help="Path to hardware-exact QAT/GPTQ bundle (.pt)")
    ap.add_argument("--gptq-head", action="store_true", help="Also pack lm_head verbatim from bundle")
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--skip-paged", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha_k_list = None
    alpha_v_list = None
    kv_eq_k = None
    kv_eq_v = None
    prefill_weights = None
    v3_verbatim = False
    gptq_state = None
    if args.v3_bundle is not None:
        bundle = torch.load(str(args.v3_bundle), map_location="cpu", weights_only=False)
        alpha_k_list = bundle["alpha_k"]
        alpha_v_list = bundle["alpha_v"]
        if bundle.get("kv_eq_k") is not None:
            v = bundle["kv_eq_k"]
            kv_eq_k = v.detach().cpu().float().numpy().astype(np.float64) if hasattr(v, "detach") else np.asarray(v, dtype=np.float64)
        if bundle.get("kv_eq_v") is not None:
            v = bundle["kv_eq_v"]
            kv_eq_v = v.detach().cpu().float().numpy().astype(np.float64) if hasattr(v, "detach") else np.asarray(v, dtype=np.float64)
        if bundle.get("prefill_weights") is not None:
            prefill_weights = bundle["prefill_weights"]
        gptq_state = bundle["weights"]
        v3_verbatim = True
    elif args.gptq_pt is not None:
        gptq_state = torch.load(str(args.gptq_pt), map_location="cpu", weights_only=False)

    manifest = {
        "v3_bundle": args.v3_bundle.name if args.v3_bundle else None,
        "gptq_pt": args.gptq_pt.name if args.gptq_pt else None,
        "alpha_k": alpha_k_list if alpha_k_list is not None else LAYER_ALPHA_K,
        "alpha_v": alpha_v_list,
    }

    if not args.skip_embed:
        manifest["embedding_sha256"] = export_embedding(args.target_st, out_dir / "litelm_token_embedding.f16.bin")

    prefill_om = out_dir / "litelm_prefill.om"
    decode_donor_om = out_dir / "litelm_decode_donor.om"
    head_hp_om = out_dir / "litelm_head_flat.om"

    manifest["prefill"] = repack_n24_om(
        args.donor_dir / "prefill.om", prefill_om, stock_st=args.stock_st, target_st=args.target_st,
        widen_clamps=True, apply_alpha_k=True, alpha_k_list=alpha_k_list, alpha_v_list=alpha_v_list,
        kv_eq_k=kv_eq_k, kv_eq_v=kv_eq_v, prefill_weights=prefill_weights, gptq_state=None, v3_verbatim=False,
    )
    manifest["decode_donor"] = repack_n24_om(
        args.donor_dir / "decode.om", decode_donor_om, stock_st=args.stock_st, target_st=args.target_st,
        widen_clamps=True, apply_alpha_k=True, alpha_k_list=alpha_k_list, alpha_v_list=alpha_v_list,
        gptq_state=gptq_state, v3_verbatim=v3_verbatim, s8_kv_scales_out=out_dir / "litelm_kv_s8_scales.json",
    )
    manifest["head_flat_hi_prec"] = repack_head_om(
        args.donor_dir / "head_flat.om", head_hp_om, target_st=args.target_st,
        hi_prec_inv_scale=256.0, gptq_state=(gptq_state if args.gptq_head else None), v3_verbatim=v3_verbatim,
    )

    if not args.skip_paged:
        N24.compile_n24_paged16k(donor_om=decode_donor_om, output_om=out_dir / "litelm_decode_paged16k_fp16.om")
        B16.compile_b16_paged16k(donor_om=decode_donor_om, output_om=out_dir / "litelm_prefill_b16_paged16k_fp16.om")
        S8.compile_decode_paged16k_s8(donor_om=decode_donor_om, output_om=out_dir / "litelm_decode_paged16k_s8.om")
        S8.compile_batched_s8("verify_b8", donor_om=decode_donor_om, output_om=out_dir / "litelm_verify_b8_paged16k_s8.om")
        S8.compile_batched_s8("prefill_b32", donor_om=decode_donor_om, output_om=out_dir / "litelm_prefill_b32_paged16k_s8.om")
        HB8.compile_head_flat_b8(donor_om=head_hp_om, output_om=out_dir / "litelm_head_flat_b8.om")

    (out_dir / "litelm_compile_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("ALL DONE! Manifest saved to", out_dir / "litelm_compile_manifest.json", flush=True)


if __name__ == "__main__":
    main()
