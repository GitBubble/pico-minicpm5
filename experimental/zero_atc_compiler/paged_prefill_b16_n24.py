#!/usr/bin/env python3
"""Full 24-Layer Weight-Shared Batch-16 Paged Prefill Compiler for MiniCPM5-1B on SS928V100.

Transforms `release_3handle/models/decode.om` (687 MB, 24 layers, rope_r qualified, ZERO ATC,
ZERO weight repacking!) into `models/prefill_b16_paged16k.om`:

  1. Spatial-W (`[1, C, H=1, W=16]`) Full 16-Lane Cube Lifting across ALL 7 linear projections
     (`q, k, v, o, gate+SiLU, up, Mul, down`) + `Quant` + `Add` -> 15.6x-16.3x bit-exact speedup
     on 680 MB of W8 weights, with `k_x = 1 BG` for every single projection (including `down_proj`)!
  2. Contiguous `[C=1, H=1, W=1536]` 16-token `RMSNorm` (`0.160 ms` / 16 tok, bit-exact) bridged via
     2D hardware `dtrans` tiled transpose (`[1536,16] <-> [16,1536]` in `0.054 ms`, bit-exact).
  3. Batched Paged Causal Attention over arbitrary 1K..32K+ pages (`Page = 1023` slots, 100% shared
     with `PagedKVPool` and `decode_paged16k.om`!):
       - Loads `k_load_1L` (523 KB) & `v_load_1L` (523 KB) ONCE per page for all 16 tokens.
       - Tail page scatters all 16 new tokens' K/V directly into `slots tail_len..tail_len+15`
         via patched `N48/N58` (`H=16`), with per-token causal masks `tail_mask[0..15]`.
       - Batched `QK M=128` (`16 tok x 8 q_heads`, 1 call/page = `0.140 ms`, 12.98x bit-exact).
       - Batched `PV M=64 x 2` (`8 tok x 8 q_heads` x 2, 2 calls/page = `0.267 ms`, 7.40x bit-exact).
       - Native DPICO Online-Softmax Merge across all 256 heads (XRAM `0x1200..0x2200`);
         `active_pages == 1` fast-path skips Merge for bit-exact parity with S1.
  4. Exports `[24, 2, 16, 128]` RAW IEEE-754 FP16 K/V directly to `out[0]`/`out[1]` (196,608 B each,
     100% bit-exact with `decode.om`'s asymmetric K / symmetric V dequantization via 16x `N757`/`N762`
     with `dstr` FP16 -> ZERO ARM CPU FP32->FP16 conversion, `< 0.5 ms` host scatter!) and
     `[16, 1536]` FP32 `next_hidden` to `out[2]` (393 KiB via 16x `N775` fused Add+FP32).
  5. Constant TEMP workspace = `8.0 MiB` (smaller than shipping `24.64 MiB`!) for 1K..32K+.

Host ABI (rebound via `svp_acl_update_data_buffer`, zero Item hacks):
  in[0] : hidden         16 x 24,576 B = 393,216 B (16 standard [1,1536,1,1] FP32 embeddings)
  in[1] : attention_mask 16 x  4,096 B =  65,536 B (16 causal tail masks FP32[1024])
  in[2] : rope_r         16 x 65,536 B = 1,048,576 B (16 RoPE matrices FP32[128,128])
  in[3] : k_pool         PagedKVPool.k_pool (header [0..272)=page_ctrl, [272..276)=u32 tail_len, [4096..8192)=hist_mask)
  in[4] : v_pool         PagedKVPool.v_pool
  out[0]: k_chunk_all    16 x 12,288 B = 196,608 B (flat [24 layers, 2 kv_heads, 16 tokens, 128] RAW FP16!)
  out[1]: v_chunk_all    16 x 12,288 B = 196,608 B (flat [24 layers, 2 kv_heads, 16 tokens, 128] RAW FP16!)
  out[2]: next_hidden    16 x 24,576 B = 393,216 B (16 standard [1,1536,1,1] FP32 hidden states; b=15 feeds head_flat!)
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List, Sequence

try:
    from . import pico_isa as P
    from . import paged_attn_n1 as N1
    from . import paged_attn_n24 as N24
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n1 as N1  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]

B = 16
PAGE_SLOTS = N24.PAGE_SLOTS               # 1023
LAYER_KV_BYTES = N24.LAYER_KV_BYTES       # 523,776
K_POOL_HDR_BYTES = N24.K_POOL_HDR_BYTES   # 8192

# Constant 8.0 MiB TEMP workspace (zero collisions, 4 KiB aligned!)
TEMP_ZERO        = 0x008000  #  32 KiB scratch
TEMP_ROPE_B      = 0x010000  # 256 KiB: [16, 128, 128] S8 (16,384 B each)
TEMP_TMASK_B     = 0x050000  #  32 KiB: [16, 1024] S16 (2,048 B each)
TEMP_HMASK       = 0x058000  #   4 KiB: [1024] S16 (2,048 B)
TEMP_KALL_S16    = 0x060000  # 192 KiB: [24, 2, 16, 128] S16 (common K export scale)
TEMP_VALL_S16    = 0x090000  # 192 KiB: [24, 2, 16, 128] S16 (common V export scale)

TEMP_H_16        = 0x100000  #  48 KiB: [1, 1536, 1, 16] canonical residual (S16 on L00, FP16 on L01..L23)
TEMP_H_16_F      = 0x110000  #  48 KiB: [1, 1536, 1, 16] FP16 (L00 dequant scratch)
TEMP_H_ROW       = 0x120000  #  48 KiB: [16, 1536] transposed RMSNorm input
TEMP_N_ROW       = 0x130000  #  48 KiB: [16, 1536] RMSNorm output
TEMP_N_16        = 0x140000  #  48 KiB: [1, 1536, 1, 16] transposed RMSNorm output
TEMP_X16         = 0x150000  #  48 KiB: [1, 1536, 1, 16] S16 Quant output

TEMP_Q16         = 0x160000  #  64 KiB: [1, 2048, 1, 16] S16 q_proj output
TEMP_Q_KV        = 0x170000  #  64 KiB: [2, 16, 8, 128] S16 transposed Q (RoPE_Q input)
TEMP_Q_BATCH     = 0x180000  #  64 KiB: [2, 16, 8, 128] S16 RoPE_Q output (QK input)

TEMP_K16         = 0x190000  #   8 KiB: [1, 256, 1, 16] S16 k_proj output
TEMP_K_H         = 0x194000  #   8 KiB: [2, 16, 128] S16 transposed K (RoPE_K input)
TEMP_KROT_H      = 0x198000  #   8 KiB: [2, 16, 128] S16 RoPE_K output
TEMP_KQ_H        = 0x19C000  #   8 KiB: [2, 16, 128] S16 k_quant output

TEMP_V16         = 0x1A4000  #   8 KiB: [1, 256, 1, 16] S16 v_proj output
TEMP_V_H         = 0x1A8000  #   8 KiB: [2, 16, 128] S16 transposed V
TEMP_VQ_H        = 0x1AC000  #   8 KiB: [2, 16, 128] S16 v_quant output

TEMP_S_BATCH     = 0x200000  # 512 KiB: [2, 128, 1024] S16 QK output
TEMP_S1_BATCH    = 0x280000  # 512 KiB: [2, 128, 1024] S16 Scale output
TEMP_S2_BATCH    = 0x300000  # 512 KiB: [2, 128, 1024] S16 MaskAdd output
TEMP_P_BATCH     = 0x380000  # 512 KiB: [2, 128, 1024] S16 Softmax output
TEMP_OP_BATCH    = 0x400000  #  64 KiB: [2, 128, 128] S16 PV output
TEMP_OACC_BATCH  = 0x410000  #  64 KiB: [2, 128, 128] S16 OnlineMerge accumulator
TEMP_O16         = 0x420000  #  64 KiB: [1, 2048, 1, 16] S16 transposed O (o_proj input)
TEMP_Y16         = 0x430000  #  48 KiB: [1, 1536, 1, 16] o_proj / down_proj output

TEMP_GATE16      = 0x440000  # 144 KiB: [1, 4608, 1, 16] S16 gate+SiLU output
TEMP_UP16        = 0x480000  # 144 KiB: [1, 4608, 1, 16] S16 up_proj output
TEMP_MUL16       = 0x4C0000  # 144 KiB: [1, 4608, 1, 16] S16 Mul output

TEMP_KSLOT       = 0x500000  # 523,776 B: 1-layer K page FP16 staging
TEMP_K_S8        = 0x590000  # 262,144 B: [2, 1024, 128] S8 k_append output
TEMP_VSLOT       = 0x600000  # 523,776 B: 1-layer V page FP16 staging
TEMP_V_S8        = 0x690000  # 262,144 B: [2, 1024, 128] S8 v_append output
NEW_TMP_BUF_SIZE = 0x800000  # 8.0 MiB constant for 1K..32K+!

# XRAM scratch layout (verified valid up to >= 0x3F00 on live SS928V100 silicon!)
XR_CTRL          = 0x1000    # [0x1000..0x1120): 288 B: active_pages(0), stride(4), pt[0..63](8..264), pad(264..272), tail_len(272)
XR_TAIL_LEN      = 0x1110    # XR_CTRL + 272 (u32 tail_len in 0..1007)
XR_P             = 0x1120    # current page index p
XR_LAST_P        = 0x1124    # active_pages - 1
XR_TAIL_K_OFF    = 0x1128    # TEMP_K_S8 + tail_len * 128
XR_TAIL_V_OFF    = 0x112C    # TEMP_V_S8 + tail_len * 128
XR_B             = 0x1130    # loop index b / g (0..15)
XR_IN0_LO        = 0x1134
XR_IN0_HI        = 0x1138
XR_IN1_LO        = 0x113C
XR_IN1_HI        = 0x1140
XR_IN2_LO        = 0x1144
XR_IN2_HI        = 0x1148
XR_K_LO          = 0x114C
XR_K_HI          = 0x1150
XR_V_LO          = 0x1154
XR_V_HI          = 0x1158
XR_OUT0_LO       = 0x115C
XR_OUT0_HI       = 0x1160
XR_OUT1_LO       = 0x1164
XR_OUT1_HI       = 0x1168
XR_OUT2_LO       = 0x116C
XR_OUT2_HI       = 0x1170
XR_K_OFF         = 0x1174
XR_V_OFF         = 0x1178
XR_T0            = 0x117C    # dynamic TEMP addr slot 0
XR_T1            = 0x1180    # dynamic TEMP addr slot 1
XR_T2            = 0x1184    # dynamic TEMP addr slot 2
XR_T3            = 0x1188    # dynamic TEMP addr slot 3
XR_T4            = 0x118C    # dynamic TEMP addr slot 4
XR_MP_PTR        = 0x1190    # XR_MP + g * 64
XR_LP_PTR        = 0x1194    # XR_LP + g * 64
XR_MACC_PTR      = 0x1198    # XR_MACC + g * 64
XR_LACC_PTR      = 0x119C    # XR_LACC + g * 64
XR_M_CUR_BASE    = 0x11A0    # current mask base (TEMP_HMASK or TEMP_TMASK_B + b*2048)

XR_MP            = 0x1200    # [0x1200..0x1600): m_p[0..255]   (256 x u32)
XR_LP            = 0x1600    # [0x1600..0x1A00): l_p[0..255]   (256 x u32)
XR_MACC          = 0x1A00    # [0x1A00..0x1E00): m_acc[0..255] (256 x u32)
XR_LACC          = 0x1E00    # [0x1E00..0x2200): l_acc[0..255] (256 x u32)


def _eq(a: int, b: int) -> bool:
    """Compare two DPICO 64-bit instruction words ignoring bit-63 parity flag."""
    return (a & 0x7FFFFFFFFFFFFFFF) == (b & 0x7FFFFFFFFFFFFFFF)


def _encode_hwc(H: int, W: int, C: int = 1) -> tuple[int, int]:
    return ((H & 0xFF) << 24) | (W & 0xFFFF), (C << 8) | (H >> 8)


def _encode_2d_stride(H: int, W: int, dtype: int = 0x08) -> tuple[int, int]:
    assert (W * 2) % 16 == 0
    ws = (W * 2) // 16
    hs = H * ws
    return ((hs & 0xFF) << 24) | ((ws & 0xFFFF) << 8) | dtype, hs >> 8


def _fmt_for_W16(lo: int) -> tuple[int, int]:
    mode = lo & 0xFF
    if mode in (0x08, 0x0A):
        return (2 << 24) | (2 << 8) | mode, 2   # 3D 16-byte granules: 16*2B = 32B = 2 granules
    if mode in (0x28, 0x2A):
        return (32 << 24) | (32 << 8) | mode, 16  # Dense byte strides: 16*2B = 32B
    raise ValueError(f"Unsupported fmt word: {lo:#010x}")


def _bump_abg(words: List[int], target_abg: int) -> List[int]:
    idx = next(i for i, w in enumerate(words) if (w & 0x7F) == 0x2E)
    old_abg = (words[idx] >> 11) & 0x1F
    if old_abg == target_abg:
        return words
    assert old_abg < target_abg <= 8, f"Cannot bump abg {old_abg} -> {target_abg}"
    w = list(words)
    w[idx] = P.w_allocbg(target_abg)
    last_fr = max(i for i, x in enumerate(w) if (x & 0x7F) == 0x30)
    pipe = (w[last_fr] >> 7) & 0xF
    extra = [P.w_frvbg(pipe, b) for b in range(old_abg, target_abg)]
    return w[:last_fr + 1] + extra + w[last_fr + 1:]


# ---------------------------------------------------------------------------
# Node Patchers (all silicon-verified bit-exact on SS928V100!)
# ---------------------------------------------------------------------------

def patch_conv177_W16(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_temp: int,
    out_temp: int,
    new_glp_off: int,
    new_start: int,
    abg: int = 3,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 177
    old_glp = (orig_words[4] >> 31) & 0xFFFFFFFF
    assert ((orig_words[5] >> 31) & 0xFFFFFFFF) == 608
    blob = bytearray(orig_ph[old_glp : old_glp + 608])

    for off in (0x000, 0x008, 0x070, 0x098, 0x0A8, 0x150):
        lo, hi = struct.unpack_from("<2I", blob, off)
        assert lo == 0x01000001
        struct.pack_into("<2I", blob, off, 0x01000010, hi)
    lo, hi = struct.unpack_from("<2I", blob, 0x0A0)
    assert lo == 0x01000010
    struct.pack_into("<2I", blob, 0x0A0, 0x01000100, hi)  # (H=1<<24) | (W=16<<4)

    in_lo, in_hi = struct.unpack_from("<2I", blob, 0x030)
    new_in_lo, _ = _fmt_for_W16(in_lo)
    struct.pack_into("<2I", blob, 0x030, new_in_lo, in_hi)

    out_lo, out_hi = struct.unpack_from("<2I", blob, 0x080)
    new_out_lo, step_mult = _fmt_for_W16(out_lo)
    struct.pack_into("<2I", blob, 0x080, new_out_lo, out_hi)

    w = list(orig_words)
    w[4] = P.w_mov_imm(0, new_glp_off)
    w[30] = P.w_mov_imm(2, in_temp)
    w[31] = P.w_mov_imm(3, out_temp)
    patched = 0
    for idx in range(len(w)):
        if (w[idx] & 0x7F) == 0x1C and ((w[idx] >> 7) & 7) == 7:
            reg = (w[idx] >> 10) & 0x3F
            imm = (w[idx] >> 31) & 0xFFFFFFFF
            if imm == 0x01000001:
                w[idx] = P.w_mov_imm(reg, 0x01000010); patched += 1
            elif imm == 0x01000010:
                w[idx] = P.w_mov_imm(reg, 0x01000100); patched += 1
    assert patched == 13
    old_step = (w[121] >> 31) & 0xFFFFFFFF
    w[121] = P.w_addi(18, 18, old_step * step_mult, P.TY_U32)
    w[125] = P.w_jc((new_start + 103) * P.WORD)
    w = _bump_abg(w, abg)
    return w, bytes(blob)


def patch_gate157_silu70_W16(
    gate_words: Sequence[int],
    silu_words: Sequence[int],
    orig_ph: bytes,
    in_temp: int,
    out_temp: int,
    gate_glp_off: int,
    silu_glp_off: int,
    gate_start: int,
) -> tuple[List[int], List[int], bytes, bytes]:
    assert len(gate_words) == 157 and len(silu_words) == 70
    g_old = (gate_words[4] >> 31) & 0xFFFFFFFF
    s_old = (silu_words[7] >> 31) & 0xFFFFFFFF
    g_blob = bytearray(orig_ph[g_old : g_old + 608])
    s_blob = bytearray(orig_ph[s_old : s_old + 432])

    for off in (0x000, 0x008, 0x070, 0x098, 0x0A8, 0x150):
        lo, hi = struct.unpack_from("<2I", g_blob, off)
        struct.pack_into("<2I", g_blob, off, 0x01000010, hi)
    lo, hi = struct.unpack_from("<2I", g_blob, 0x0A0)
    assert lo == 0x01000010
    struct.pack_into("<2I", g_blob, 0x0A0, 0x01000100, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", g_blob, off)
        nlo, _ = _fmt_for_W16(lo)
        struct.pack_into("<2I", g_blob, off, nlo, hi)

    n_el = 4608 * B  # 73,728
    for off in (0x000, 0x070):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        struct.pack_into("<2I", s_blob, off, 0x01000010, hi)
    for off in (0x008, 0x0A0):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        struct.pack_into("<2I", s_blob, off, (1 << 24) | n_el, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        nlo, _ = _fmt_for_W16(lo)
        struct.pack_into("<2I", s_blob, off, nlo, hi)

    gw = list(gate_words)
    gw[4] = P.w_mov_imm(0, gate_glp_off)
    gw[30] = P.w_mov_imm(2, in_temp)
    for idx in range(len(gw)):
        if (gw[idx] & 0x7F) == 0x1C and ((gw[idx] >> 7) & 7) == 7:
            reg = (gw[idx] >> 10) & 0x3F
            imm = (gw[idx] >> 31) & 0xFFFFFFFF
            if imm == 0x01000001:
                gw[idx] = P.w_mov_imm(reg, 0x01000010)
            elif imm == 0x01000010:
                gw[idx] = P.w_mov_imm(reg, 0x01000100)
    orig_y_ub = (gw[76] >> 31) & 0xFFFFFFFF
    if orig_y_ub == 0x2800C000:
        # Even layers: x=[0x00000..0x0C000), y=[0x0C000..0x30000), silu_tmp=[0x30000..0x54000), w=[0x1B7400..0x200000)
        y_ub = 0x00C000
    elif orig_y_ub == 0x281F1C00:
        # Odd layers: w=[0x00000..0x48C00), y=[0x50000..0x74000), silu_tmp=[0x74000..0x98000), x=[0x1F4000..0x200000)
        y_ub = 0x050000
        gw[76] = P.w_mov_imm(16, 0x28000000 + y_ub)
    else:
        raise AssertionError(f"Unexpected gate[76] UB base: {orig_y_ub:#010x}")
    assert _eq(gw[111], P.w_addi(16, 16, 192, P.TY_U32))
    gw[111] = P.w_addi(16, 16, 192 * B, P.TY_U32)
    gw[115] = P.w_jc((gate_start + 94) * P.WORD)

    sw = list(silu_words)
    sw[4] = P.w_mov_imm(2, out_temp)
    sw[7] = P.w_mov_imm(5, silu_glp_off)
    sw[28] = P.w_mov_imm(6, n_el)
    sw[33] = P.w_mov_imm(11, y_ub)
    sw[34] = P.w_mov_imm(12, y_ub + n_el * 2)
    return gw, sw, bytes(g_blob), bytes(s_blob)


def patch_mul101_W16(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in0: int,
    in1: int,
    out_t: int,
    new_glp_off: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 101
    old_glp = (orig_words[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 544])
    n_el = 4608 * B
    for off in (0x118, 0x140, 0x1B0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, 0x01000010, hi)
    for off in (0x008, 0x148, 0x1B8):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, hi)
    for off in (0x128, 0x170, 0x1E0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        nlo, _ = _fmt_for_W16(lo)
        struct.pack_into("<2I", blob, off, nlo, hi)

    w = list(orig_words)
    w[5] = P.w_mov_imm(1, in0)
    w[6] = P.w_mov_imm(2, in1)
    w[7] = P.w_mov_imm(3, out_t)
    w[10] = P.w_mov_imm(6, new_glp_off)
    w[36] = P.w_mov_imm(4, n_el)
    for idx in (54, 64):
        w[idx] = P.w_mov_imm(14, 0x01000010)
    for idx in (57, 67):
        w[idx] = P.w_mov_imm(14, (1 << 24) | n_el)
    return w, bytes(blob)


def patch_quant67_W16(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 67
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * B
    for off in (0x000, 0x070):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, 0x01000010, hi)
    for off in (0x008, 0x0A0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", blob, off)
        nlo, _ = _fmt_for_W16(lo)
        struct.pack_into("<2I", blob, off, nlo, hi)
    w = list(orig_words)
    w[3] = P.w_mov_imm(1, in_t)
    w[4] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[28] = P.w_mov_imm(6, n_el)
    return w, bytes(blob)


def patch_add_W16(
    orig_words: Sequence[int],
    old_start: int,
    orig_ph: bytes,
    in0: int,
    in1: int,
    out_t: int,
    new_glp_off: int,
    new_start: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) in (95, 99)
    old_glp = (orig_words[7] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * B
    for off in (0x00, 0x70):
        struct.pack_into("<2I", blob, off, 0x01000010, 1536 << 8)
    for off in (0x08, 0xA0):
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, 0x00000100)
    for off in (0x30, 0x80):
        lo = struct.unpack_from("<I", blob, off)[0]
        mode = lo & 0xFF
        struct.pack_into("<I", blob, off, (2 << 24) | (2 << 8) | mode)
    w = list(orig_words)
    w[7] = P.w_mov_imm(3, new_glp_off)
    w[24] = P.w_mov_imm(2, in0)
    w[25] = P.w_mov_imm(3, in1)
    w[26] = P.w_mov_imm(4, n_el)
    w[27] = P.w_mov_imm(5, out_t)
    return P.relocate_slice(w, old_start, new_start), bytes(blob)


def patch_scale83_W16(
    orig_words: Sequence[int],
    old_start: int,
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
    new_start: int,
) -> tuple[List[int], bytes]:
    """Lift L00's 83w S16->FP16 dequant node (N01 / N30) to W=16!"""
    assert len(orig_words) == 83
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * B
    struct.pack_into("<2I", blob, 0x008, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x118, 0x01000010, 1536 << 8)
    struct.pack_into("<I",  blob, 0x128, 0x0200020A)
    struct.pack_into("<2I", blob, 0x140, 0x01000010, 1536 << 8)
    struct.pack_into("<I",  blob, 0x170, 0x02000208)

    w = list(orig_words)
    w[5] = P.w_mov_imm(1, in_t)
    w[6] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[35] = P.w_mov_imm(3, n_el)
    assert _eq(w[50], P.w_mov_imm(10, 1)) and _eq(w[51], P.w_mov_imm(13, 262))
    w[50] = P.w_mov_imm(10, 0x01000010)
    w[51] = P.w_mov_imm(13, 1536 << 8)
    assert _eq(w[53], P.w_mov_imm(10, 0x01000600))
    w[53] = P.w_mov_imm(10, (1 << 24) | n_el)
    return P.relocate_slice(w, old_start, new_start), bytes(blob)


def make_transpose_tile(
    tmpl_n04: Sequence[int],
    ph_n04: bytes,
    H: int,
    W_d: int,
    in_temp: int,
    out_temp: int,
    g_tr: int,
    g_pass: int,
    in_stride_w_elems: int | None = None,
    out_stride_w_elems: int | None = None,
    dtype: int = 0x08,
) -> tuple[List[int], bytes, bytes]:
    """Silicon-verified bit-exact 2D hardware `dtrans` transpose [H, W_d] -> [W_d, H] (abg=1, 14.5 us)!"""
    assert len(tmpl_n04) == 69
    old_glp = (tmpl_n04[12] >> 31) & 0xFFFFFFFF
    blob = bytearray(ph_n04[old_glp : old_glp + 240])
    in_hwc = _encode_hwc(H, W_d, 1)
    out_hwc = _encode_hwc(W_d, H, 1)
    in_st = _encode_2d_stride(H, in_stride_w_elems or W_d, dtype)
    out_st = _encode_2d_stride(W_d, out_stride_w_elems or H, dtype)

    struct.pack_into("<2I", blob, 0x00, *in_hwc)
    struct.pack_into("<2I", blob, 0x08, *in_hwc)
    struct.pack_into("<2I", blob, 0x10, 0x00000010 | dtype, 0)
    struct.pack_into("<2I", blob, 0x30, *in_st)
    ubt_f = 0x0010 | dtype
    struct.pack_into("<2I", blob, 0x70, *in_hwc)
    struct.pack_into("<2I", blob, 0x78, *out_hwc)
    struct.pack_into("<2I", blob, 0x80, (ubt_f << 16) | ubt_f, 0)
    struct.pack_into("<2I", blob, 0x88, 0x00000003, 0)
    struct.pack_into("<2I", blob, 0xC8, *out_hwc)
    struct.pack_into("<2I", blob, 0xD8, *out_st)

    ubt_pass = bytearray(blob[0x70:0xC8])
    n_el = H * W_d
    struct.pack_into("<2I", ubt_pass, 0x00, *out_hwc)
    struct.pack_into("<2I", ubt_pass, 0x08, (1 << 24) | n_el, 0x00000100)
    p_in = 0x0110 | dtype
    p_out = 0x0050 | dtype
    struct.pack_into("<2I", ubt_pass, 0x10, (p_out << 16) | p_in, 0)
    struct.pack_into("<2I", ubt_pass, 0x18, 1, 0)
    ubt_pass.extend(b"\x00" * 8)  # 96 B (16B aligned)

    w = list(tmpl_n04)
    w[4] = P.w_mov_imm(0, in_temp)
    w[5] = P.w_mov_imm(1, out_temp)
    w[12] = P.w_mov_imm(8, g_tr)
    mid = [
        w[36], P.w_mov_imm(9, 131072), w[37],
        P.w_enew(9), P.w_eset(P.PIPE_UBT, 9), P.w_ewait(P.PIPE_XR, 9),
        P.w_mov_imm(6, 0x610), P.w_mov_imm(7, 88), P.w_mov_imm(8, g_pass), w[13],
        P.w_enew(9), P.w_eset(P.PIPE_XR, 9), P.w_ewait(P.PIPE_UBT, 9), w[23],
        P.w_mov_imm(6, 131072), P.w_mov_imm(9, 0x80000000), w[37],
        w[38], w[39], w[40], w[41],
    ]
    return w[:35] + mid + w[42:], bytes(blob), bytes(ubt_pass)


def emit_transpose_c_to_b(
    out: List[int],
    append_ph,
    tmpl_n04: Sequence[int],
    ph_n04: bytes,
    C: int,
    in_c16: int,
    out_bc: int,
    tile_h: int = 256,
    dtype: int = 0x08,
) -> int:
    """Transpose [C, 16] -> [16, C] in tiles of [tile_h, 16]; returns total abg consumed."""
    assert C % tile_h == 0
    n_tiles = C // tile_h
    for t in range(n_tiles):
        g_tr = append_ph(b"")
        g_pass = g_tr + 240
        w, bt, bp = make_transpose_tile(
            tmpl_n04, ph_n04, tile_h, B,
            in_c16 + t * tile_h * B * 2,
            out_bc + t * tile_h * 2,
            g_tr, g_pass,
            out_stride_w_elems=C,
            dtype=dtype,
        )
        append_ph(bt); append_ph(bp)
        out.extend(w)
    return n_tiles


def emit_transpose_b_to_c(
    out: List[int],
    append_ph,
    tmpl_n04: Sequence[int],
    ph_n04: bytes,
    C: int,
    in_bc: int,
    out_c16: int,
    tile_w: int = 256,
    dtype: int = 0x08,
) -> int:
    """Transpose [16, C] -> [C, 16] in tiles of [16, tile_w]; returns total abg consumed."""
    assert C % tile_w == 0
    n_tiles = C // tile_w
    for t in range(n_tiles):
        g_tr = append_ph(b"")
        g_pass = g_tr + 240
        w, bt, bp = make_transpose_tile(
            tmpl_n04, ph_n04, B, tile_w,
            in_bc + t * tile_w * 2,
            out_c16 + t * tile_w * B * 2,
            g_tr, g_pass,
            in_stride_w_elems=C,
            dtype=dtype,
        )
        append_ph(bt); append_ph(bp)
        out.extend(w)
    return n_tiles


def emit_rmsnorm_16_loop(
    out: List[int],
    append_ph,
    rms_words: Sequence[int],
    old_start: int,
    orig_ph: bytes,
    in_row_base: int,
    out_row_base: int,
) -> None:
    """Silicon-verified bit-exact 16-token contiguous W=1536 RMSNorm loop (0.160 ms, abg=128 == 0 mod 8)!"""
    assert len(rms_words) == 299
    old_glp = (rms_words[6] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 528])
    struct.pack_into("<2I", blob, 0x000, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x030, 0xC000C00A, 0x00000000)
    struct.pack_into("<2I", blob, 0x1E0, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x1F0, 0xC000C00A, 0x00000000)
    new_glp = append_ph(bytes(blob))

    a = P.AsmBuilder(len(out))
    a.emit(P.w_mov_imm(20, 0))
    a.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(a.finish())

    loop_s = len(out)
    la = P.AsmBuilder(loop_s)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 3072, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_row_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_row_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 22))
    out.extend(la.finish())

    w = list(rms_words)
    w[6] = P.w_mov_imm(2, new_glp)
    assert (w[51] & 0x7F) == 0x02 and (w[244] & 0x7F) == 0x02
    w[51] = P.w_mov_raml2reg(3, XR_T0)
    w[52] = P.w_mov_imm(4, 0x01000600)
    w[53] = P.w_mov_imm(5, 0x00000100)
    w[244] = P.w_mov_raml2reg(6, XR_T1)
    w[263] = P.w_mov_imm(9, 0x01000600)
    w[264] = P.w_mov_imm(10, 0x00000100)
    out.extend(P.relocate_slice(w, old_start, len(out)))

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(loop_s * P.WORD))
    out.extend(lt.finish())


def patch_rope329(
    orig_words: Sequence[int],
    old_start: int,
    new_start: int,
    xr_in: int,
    xr_rope: int,
    xr_out: int,
    n_heads: int,
    head_stride: int,
) -> List[int]:
    """Patch 329w RoPE_Q (n_heads=8, stride=256) or RoPE_K (n_heads=2, stride=4096) with dynamic XRAM addrs!"""
    assert len(orig_words) == 329
    w = list(orig_words)
    # Output base: [35] X2, [36] X3
    w[35] = P.w_mov_raml2reg(2, xr_out)
    w[36] = P.w_mov_raml2reg(3, xr_out)
    # Loop bound: [39] cmpi X4, #(n_heads - 1), pred=<
    assert (w[39] & 0x7F) == 0x11
    w[39] = P.w_cmpi(4, n_heads - 1, P.CMP_LT, P.TY_U32)
    # RoPE matrix base: [45] X9, [167] X9
    w[45] = P.w_mov_raml2reg(9, xr_rope)
    w[167] = P.w_mov_raml2reg(9, xr_rope)
    # Input base: [49] X13, [171] X14
    w[49] = P.w_mov_raml2reg(13, xr_in)
    w[171] = P.w_mov_raml2reg(14, xr_in)
    # Head stride: [51] muli X15, X4, #256; [173] muli X16, X4, #256; [152] addi X12; [155] mov X7; [305] addi X13
    assert _eq(w[51], P.w_muli(15, 4, 256, P.TY_U32))
    assert _eq(w[173], P.w_muli(16, 4, 256, P.TY_U32))
    assert _eq(w[152], P.w_addi(12, 12, 256, P.TY_U32))
    assert _eq(w[155], P.w_mov_imm(7, 256))
    assert _eq(w[305], P.w_addi(13, 13, 256, P.TY_U32))
    w[51] = P.w_muli(15, 4, head_stride, P.TY_U32)
    w[173] = P.w_muli(16, 4, head_stride, P.TY_U32)
    w[152] = P.w_addi(12, 12, head_stride, P.TY_U32)
    w[155] = P.w_mov_imm(7, head_stride)
    w[305] = P.w_addi(13, 13, head_stride, P.TY_U32)
    return P.relocate_slice(w, old_start, new_start)


def patch_kv_quant67_b16(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
) -> tuple[List[int], bytes]:
    """Lift N47_kquant / N56_vquant (67w, abg=1) from [2,1,128] (256 elems) to [2,16,128] (4096 elems)!"""
    assert len(orig_words) == 67
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    # [C=2, H=16, W=128] -> 4096 elems; W_stride=16 (256B), H_stride=16*16=256=0x100 -> (0x00001008, 1)
    for off in (0x000, 0x070):
        struct.pack_into("<2I", blob, off, 0x10000080, 0x00000200)
    for off in (0x008, 0x0A0):
        struct.pack_into("<2I", blob, off, 0x01001000, 0x00000100)
    for off in (0x030, 0x080):
        struct.pack_into("<2I", blob, off, 0x00001008, 0x00000001)
    w = list(orig_words)
    w[3] = P.w_mov_imm(1, in_t)
    w[4] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[28] = P.w_mov_imm(6, 4096)
    return w, bytes(blob)


def patch_kv_export71_b16_to_temp(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
) -> tuple[List[int], bytes]:
    """Lift N53_kexp / N57_vexp (71w, abg=8) from [2,128] to [32,128] (4096 S16 elems)
    writing into TEMP_KALL_S16 / TEMP_VALL_S16 + L*8192 (common K/V export scale)."""
    assert len(orig_words) == 71
    old_glp = (orig_words[15] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    # [C=1, H=32, W=128]: 4096 elems, W_stride=16, H_stride=32*16=512=0x200 -> (0x00001008, 2)
    for off in (0x000, 0x070):
        struct.pack_into("<2I", blob, off, 0x20000080, 0x00000100)
    for off in (0x008, 0x0A0):
        struct.pack_into("<2I", blob, off, 0x01001000, 0x00000100)
    for off in (0x030, 0x080):
        struct.pack_into("<2I", blob, off, 0x00001008, 0x00000002)

    w = list(orig_words)
    w[11] = P.w_mov_imm(7, in_t)
    w[12] = P.w_mov_imm(8, out_t)
    w[15] = P.w_mov_imm(11, new_glp_off)
    assert _eq(w[34], P.w_mov_imm(4, 256))
    w[34] = P.w_mov_imm(4, 4096)
    return w, bytes(blob)


def patch_kv_append118_b16(
    orig_words: Sequence[int],
    orig_ph: bytes,
    kv_slot_t: int,
    kv_q_h_t: int,
    kv_s8_t: int,
    xr_tail_dst: int,
    g1_off: int,
    g2_off: int,
    new_start: int,
) -> tuple[List[int], bytes, bytes]:
    """Patch N48_kapp / N58_vapp (118w, abg=2):
      Part 1: convert 1-layer page [2, 1023, 128] FP16 (kv_slot_t) -> [2, 1024, 128] S8 (kv_s8_t)
      Guard : if p != last_p (history page), skip Part 2!
      Part 2: scatter ALL 16 new tokens [2, 16, 128] (kv_q_h_t) -> kv_s8_t + tail_len*128 (head0 & head1)!
    """
    assert len(orig_words) == 118
    old_g1 = (orig_words[9] >> 31) & 0xFFFFFFFF
    old_g2 = (orig_words[56] >> 31) & 0xFFFFFFFF
    b1 = bytes(orig_ph[old_g1 : old_g1 + 432])
    b2 = bytearray(orig_ph[old_g2 : old_g2 + 432])
    # Patch part2 GLP from [C=2, H=1, W=128] (256 elems) -> [C=2, H=16, W=128] (4096 elems)!
    # dst+0x198 ALREADY has H_stride=0x2000 (131,072 B between head 0 and head 1) — UNCHANGED!
    struct.pack_into("<2I", b2, 0x000, 0x10000080, 0x00000200)
    struct.pack_into("<2I", b2, 0x008, 0x01001000, 0x00000100)
    struct.pack_into("<2I", b2, 0x030, 0x00001008, 0x00000001)
    struct.pack_into("<2I", b2, 0x078, 0x01001000, 0x00000100)
    struct.pack_into("<2I", b2, 0x188, 0x10000080, 0x00000200)

    w = list(orig_words)
    w[4] = P.w_mov_imm(0, kv_s8_t)
    w[5] = P.w_mov_imm(1, kv_slot_t)
    w[9] = P.w_mov_imm(5, g1_off)
    w[52] = P.w_mov_imm(1, kv_q_h_t)
    w[56] = P.w_mov_imm(5, g2_off)
    assert _eq(w[73], P.w_mov_imm(3, 256))
    w[73] = P.w_mov_imm(3, 4096)

    # Replace [42] `addi X0, X0, #130944` with `mov.raml2reg X0, xr_tail_dst` AND insert
    # conditional jump over Part 2 when p != last_p!
    assert _eq(w[42], P.w_addi(0, 0, 130944, P.TY_U32))
    w[42] = P.w_mov_raml2reg(0, xr_tail_dst)
    # Wait: keep [43..51] (part1 drain before reusing bg[0] or freeing!), then check p == last_p right at [52]!
    # Find where frvbg starts (around [92]):
    fr_idx = next(i for i in range(85, 105) if (w[i] & 0x7F) == 0x30)
    # Insert 4-word guard right BEFORE [52]:
    #   mov.raml2reg X20, XR_P
    #   mov.raml2reg X21, XR_LAST_P
    #   cmp X20, X21, NE
    #   jc (new_start + fr_idx + 4) * 8
    guard = [
        P.w_mov_raml2reg(20, XR_P),
        P.w_mov_raml2reg(21, XR_LAST_P),
        P.w_cmp(20, 21, P.CMP_NE, P.TY_U32),
        P.w_jc((new_start + fr_idx + 4) * P.WORD),
    ]
    out_w = w[:52] + guard + w[52:]
    return out_w, b1, bytes(b2)


def patch_qk_M128(
    orig_words: Sequence[int],
    orig_ph: bytes,
    old_start: int,
    new_start: int,
    q_temp: int,
    k_temp: int,
    s_temp: int,
    new_glp_off: int,
    abg: int = 8,
) -> tuple[List[int], bytes]:
    """Silicon-verified bit-exact M=128 QK (0/262144 mismatches, 0.140 ms, 12.98x speedup)!"""
    assert len(orig_words) == 450
    M = 128
    old_glp = (orig_words[5] >> 31) & 0xFFFFFFFF
    blob = bytes(orig_ph[old_glp : old_glp + 576])
    w = list(orig_words)
    w[5] = P.w_mov_imm(1, new_glp_off)
    for idx in (47, 50, 53):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x080003C0
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x03C0)
    for idx in (61, 64, 70, 76, 79, 140, 143, 149, 266, 269):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x08000080
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x0080)
    for idx in (156, 159, 162, 360, 363, 366):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x08000040
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x0040)
    w[58] = P.w_muli(15, 4, M * 256, P.TY_U32)
    w[243] = P.w_muli(16, 4, M * 256, P.TY_U32)
    w[203] = P.w_mov_imm(7, M * 2048)
    w[210] = P.w_mov_imm(7, M)
    w[30] = P.w_mov_imm((w[30] >> 10) & 0x3F, s_temp)
    w[31] = P.w_mov_imm((w[31] >> 10) & 0x3F, s_temp)
    for ki in (40, 214):
        w[ki] = P.w_mov_imm((w[ki] >> 10) & 0x3F, k_temp)
    for qi in (56, 241):
        w[qi] = P.w_mov_imm((w[qi] >> 10) & 0x3F, q_temp)
    w = P.relocate_slice(w, old_start, new_start)
    w = _bump_abg(w, abg)
    return w, blob


def patch_pv_M64(
    orig_words: Sequence[int],
    orig_ph: bytes,
    old_start: int,
    new_start: int,
    p_temp: int,
    v_temp: int,
    o_temp: int,
    new_glp_off: int,
    p_kv_stride: int = 262144,
    o_kv_stride: int = 32768,
) -> tuple[List[int], bytes]:
    """Silicon-verified bit-exact M=64 PV (0/16384 mismatches, 0.134 ms/call, 7.40x speedup)!
    Uses explicit kv1 strides (262144 for P, 32768 for O) so two calls cover b=0..7 and b=8..15
    inside the unified [2 kv_heads, 128, ...] layout!"""
    assert len(orig_words) == 532
    M = 64
    old_glp = (orig_words[5] >> 31) & 0xFFFFFFFF
    blob = bytes(orig_ph[old_glp : old_glp + 672])
    w = list(orig_words)
    w[5] = P.w_mov_imm(1, new_glp_off)
    for idx in (52, 55, 58):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x08000060
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x0060)
    for idx in (66, 69, 75, 81, 84, 164, 167, 173, 306, 309):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x08000400
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x0400)
    for idx in (180, 183, 186, 419, 422, 425):
        assert ((w[idx] >> 31) & 0xFFFFFFFF) == 0x08000020
        w[idx] = P.w_mov_imm((w[idx] >> 10) & 0x3F, (M << 24) | 0x0020)
    w[63] = P.w_muli(15, 4, p_kv_stride, P.TY_U32)
    w[283] = P.w_muli(16, 4, p_kv_stride, P.TY_U32)
    w[243] = P.w_mov_imm(7, o_kv_stride)
    w[250] = P.w_mov_imm(7, M)
    w[35] = P.w_mov_imm((w[35] >> 10) & 0x3F, o_temp)
    w[36] = P.w_mov_imm((w[36] >> 10) & 0x3F, o_temp)
    for vi in (45, 254):
        w[vi] = P.w_mov_imm((w[vi] >> 10) & 0x3F, v_temp)
    for pi in (61, 281):
        w[pi] = P.w_mov_imm((w[pi] >> 10) & 0x3F, p_temp)
    return P.relocate_slice(w, old_start, new_start), blob


def emit_scale_16_loop(
    out: List[int],
    sc_words: Sequence[int],
    in_base: int,
    out_base: int,
) -> None:
    """Loop N50_scale (88w, abg=1) 16 times over [2,128,1024] in 32 KiB chunks (total abg=16 == 0 mod 8)."""
    assert len(sc_words) == 88
    assert not any((x & 0x7F) in (0x24, 0x25, 0x26) for x in sc_words)
    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 32768, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 22))
    out.extend(la.finish())

    w = list(sc_words)
    w[5] = P.w_mov_raml2reg(1, XR_T0)
    w[6] = P.w_mov_raml2reg(2, XR_T1)
    out.extend(w)

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def emit_maskadd_16_loop(
    out: List[int],
    append_ph,
    ma_words: Sequence[int],
    orig_ph: bytes,
    in_base: int,
    out_base: int,
) -> None:
    """Loop N51_maskadd (124w, abg=4) over token b=0..15 (total abg=64 == 0 mod 8).
    Patches C=2 kv-head stride in GLP (+0x030 & +0x260) from 16 KiB (hi=0x04) to 256 KiB (hi=0x40),
    and selects TEMP_HMASK on history pages (p != last_p) or TEMP_TMASK_B + b*2048 on tail page!"""
    assert len(ma_words) == 124
    assert not any((x & 0x7F) in (0x24, 0x25, 0x26) for x in ma_words)
    old_glp = (ma_words[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 640])
    for off in (0x030, 0x260):
        lo, hi = struct.unpack_from("<2I", blob, off)
        assert lo == 0x00008008 and hi == 0x00000004, f"Unexpected maskadd stride at +{off:#x}: {lo:#x} {hi:#x}"
        struct.pack_into("<2I", blob, off, 0x00008008, 0x00000040)
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 16384, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 22))
    # Select mask: TEMP_TMASK_B + b*2048 if p == last_p else TEMP_HMASK
    la.emit(P.w_mov_raml2reg(23, XR_P))
    la.emit(P.w_mov_raml2reg(24, XR_LAST_P))
    la.emit(P.w_mov_imm(25, TEMP_HMASK))
    la.emit(P.w_cmp(23, 24, P.CMP_NE, P.TY_U32))
    la.jc("ma_mask_ready")
    la.emit(P.w_muli(25, 20, 2048, P.TY_U32))
    la.emit(P.w_addi(25, 25, TEMP_TMASK_B, P.TY_U32))
    la.label("ma_mask_ready")
    la.emit(P.w_mov_reg2raml(XR_M_CUR_BASE, 25))
    out.extend(la.finish())

    w = list(ma_words)
    w[5] = P.w_mov_raml2reg(1, XR_T0)
    w[6] = P.w_mov_raml2reg(2, XR_M_CUR_BASE)
    w[7] = P.w_mov_raml2reg(3, XR_T1)
    w[10] = P.w_mov_imm(6, new_glp)
    out.extend(w)

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def build_instrumented_softmax_b16(sm_words: Sequence[int], new_start: int) -> List[int]:
    """Adapt N24's silicon-proven 112w Softmax to read dynamic XR_T0/XR_T1 and capture
    m_p/l_p into dynamic XRAM pointers XR_MP_PTR/XR_LP_PTR (abg=1)."""
    assert len(sm_words) == 112
    assert (sm_words[59] & 0x7F) == 0x26
    assert (sm_words[64] & 0x7FFFFFFFFFFFFFFF) == 0x102B
    assert (sm_words[75] & 0x7FFFFFFFFFFFFFFF) == 0x102B
    assert (sm_words[92] & 0x7F) == 0x24
    assert sm_words[93] == P.w_nop()

    cap_m = [
        P.w_mov_imm(20, 16),
        P.w_sub(20, 20, 5, P.TY_S32),        # X20 = h = 16 - X5 (0..15)
        P.w_muli(20, 20, 4, P.TY_U32),       # X20 = 4 * h
        P.w_mov_raml2reg(21, XR_MP_PTR),
        P.w_add(21, 21, 20, P.TY_U32),       # X21 = &m_p[g*16 + h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = m_p in s32 Q8
        P.w_addi(22, 22, 65536, P.TY_U32),   # bias +256.0 -> positive u32!
        P.w_mov_reg2ram(21, 22),
    ]
    cap_l = [
        P.w_mov_raml2reg(21, XR_LP_PTR),
        P.w_add(21, 21, 20, P.TY_U32),       # X21 = &l_p[g*16 + h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = l_p in u32 Q8
        P.w_mov_reg2ram(21, 22),
    ]

    part_a = list(sm_words[:65])
    part_a[2] = P.w_mov_raml2reg(0, XR_T0)
    part_a[3] = P.w_mov_raml2reg(1, XR_T1)
    part_b = list(sm_words[65:76])
    part_c = list(sm_words[76:])
    out = part_a + cap_m + part_b + cap_l + part_c

    idx_cmpi = 58
    idx_jnc = 59
    idx_nop = 65 + len(cap_m) + len(part_b) + len(cap_l) + (93 - 76)
    idx_jmp = idx_nop - 1
    assert out[idx_nop] == P.w_nop()
    assert (out[idx_jmp] & 0x7F) == 0x24
    out[idx_jnc] = P.w_jnc((new_start + idx_nop) * P.WORD)
    out[idx_jmp] = P.w_jmp((new_start + idx_cmpi) * P.WORD)
    return out


def emit_softmax_16_loop(
    out: List[int],
    sm_words: Sequence[int],
    in_base: int,
    out_base: int,
) -> None:
    """Loop instrumented Softmax 16 times over g=0..15 (256 total rows, abg=16 == 0 mod 8)."""
    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 32768, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 22))
    la.emit(P.w_muli(21, 20, 64, P.TY_U32))
    la.emit(P.w_addi(22, 21, XR_MP, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_MP_PTR, 22))
    la.emit(P.w_addi(22, 21, XR_LP, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_LP_PTR, 22))
    out.extend(la.finish())

    out.extend(build_instrumented_softmax_b16(sm_words, len(out)))

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def build_merge_node_b16(new_start: int, merge_glp_ph_off: int) -> List[int]:
    """Silicon-proven Online-Softmax Merge node (abg=4) parameterized by dynamic XRAM slots:
    XR_T0 (O_p group), XR_T1 (O_acc group), XR_MP_PTR, XR_LP_PTR, XR_MACC_PTR, XR_LACC_PTR."""
    a = P.AsmBuilder(new_start)
    a.emit(P.w_fset(P.PIPE_S, 30, 1))
    a.emit(P.w_fset(P.PIPE_S, 30, 0))
    a.emit(P.w_actva(0))
    a.emit(P.w_allocbg(4))

    # 1) Load decode.om's vexp LUT into pipe8 glp[35..69]
    a.emit(P.w_mov_imm(2, 160))
    a.emit(P.w_mov_imm(3, 0x4D0))
    a.emit(P.w_mov_imm(4, N24.PH_DEC_VEXP_A))
    a.emit(P.w_ldxr(P.BASE_INST, 3, 4, 2))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_XR, 2))
    a.emit(P.w_ewait(P.PIPE_V, 2))
    a.emit(P.w_mov_imm(3, 160))
    a.emit(P.w_ldgp(P.PIPE_V, 35, 3, 0x4D0))

    a.emit(P.w_mov_imm(3, 144))
    a.emit(P.w_mov_imm(4, 0xC00))
    a.emit(P.w_mov_imm(5, N24.PH_DEC_VEXP_B))
    a.emit(P.w_ldxr(P.BASE_INST, 4, 5, 3))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_XR, 2))
    a.emit(P.w_ewait(P.PIPE_V, 2))
    a.emit(P.w_mov_imm(3, 144))
    a.emit(P.w_ldgp(P.PIPE_V, 55, 3, 0xC00))

    # 2) Load 432 B Merge GLP ([16, 128] S16 <-> FP16 with dld=1/256, v_out=256)
    a.emit(P.w_mov_imm(1, 0x5A0))
    a.emit(P.w_mov_imm(2, 432))
    a.emit(P.w_mov_imm(3, merge_glp_ph_off))
    a.emit(P.w_ldxr(P.BASE_INST, 1, 3, 2))
    for pipe in (P.PIPE_DLD, P.PIPE_DST, P.PIPE_V):
        a.emit(P.w_enew(1))
        a.emit(P.w_eset(P.PIPE_XR, 1))
        a.emit(P.w_ewait(pipe, 1))
    a.emit(P.w_mov_imm(2, 112))
    a.emit(P.w_ldgp(P.PIPE_DLD, 0, 2, 0x5A0))
    a.emit(P.w_mov_imm(2, 40))
    a.emit(P.w_ldgp(P.PIPE_DST, 0, 2, 0x610))
    a.emit(P.w_mov_imm(2, 280))
    a.emit(P.w_ldgp(P.PIPE_V, 0, 2, 0x638))

    # 3) Load bank 0 (O_acc if p > 0 else O_p) & bank 1 (O_p)
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(9, XR_T1))
    a.emit(P.w_cmpi(20, 0, P.CMP_NE, P.TY_U32))
    a.jc("src0_ready")
    a.emit(P.w_mov_raml2reg(9, XR_T0))
    a.label("src0_ready")
    a.emit(P.w_mov_raml2reg(10, XR_T0))

    a.emit(P.w_mov_imm(12, 0))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_dld(P.BASE_TEMP, 12, 9, 13, swid=0))
    a.emit(P.w_mov_imm(12, N24.FP16_INV256))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_sglp(P.PIPE_DLD, 8, 12, 13))
    a.emit(P.w_mov_imm(12, 0x80000))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_dld(P.BASE_TEMP, 12, 10, 13, swid=0))
    a.emit(P.w_enew(1))
    a.emit(P.w_eset(P.PIPE_DLD, 1))
    a.emit(P.w_ewait(P.PIPE_V, 1))

    # 4) Branch p == 0 vs p > 0
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_cmpi(20, 0, P.CMP_NE, P.TY_U32))
    a.jc("merge_p_gt0")

    # p == 0: copy m_p -> m_acc, l_p -> l_acc; zero bank 0 -> vvasltc stores O_p -> O_acc
    a.emit(P.w_mov_imm(20, 0))
    a.emit(P.w_mov_imm(21, 0))
    a.emit(P.w_mov_imm(15, 0))
    a.emit(P.w_mov_imm(16, 128))
    a.label("init_loop")
    a.emit(P.w_mov_raml2reg(22, XR_MP_PTR)); a.emit(P.w_add(22, 22, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 22))
    a.emit(P.w_mov_raml2reg(22, XR_MACC_PTR)); a.emit(P.w_add(22, 22, 20, P.TY_U32))
    a.emit(P.w_mov_reg2ram(22, 23))
    a.emit(P.w_mov_raml2reg(22, XR_LP_PTR)); a.emit(P.w_add(22, 22, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 22))
    a.emit(P.w_mov_raml2reg(22, XR_LACC_PTR)); a.emit(P.w_add(22, 22, 20, P.TY_U32))
    a.emit(P.w_mov_reg2ram(22, 23))
    a.emit(P.w_vsemad_f16(21, 21, 15, 16, 15))
    a.emit(P.w_bar())
    a.emit(P.w_addi(20, 20, 4, P.TY_U32))
    a.emit(P.w_addi(21, 21, 256, P.TY_U32))
    a.emit(P.w_cmpi(20, 64, P.CMP_LT, P.TY_U32))
    a.jc("init_loop")
    a.jmp("merge_store")

    # p > 0: 16-head Online-Softmax Merge (Q8 l + Q12 r/w RNE + zero-overflow guard)
    a.label("merge_p_gt0")
    a.emit(P.w_mov_imm(4, 0))
    a.emit(P.w_mov_imm(11, 0x80000009))
    a.emit(P.w_mov_imm(15, 0))
    a.emit(P.w_mov_imm(16, 128))
    a.emit(P.w_mov_imm(17, 16))
    a.emit(P.w_mov_imm(18, 0x1000))
    a.emit(P.w_mov_imm(19, 4096))
    a.emit(P.w_mov_imm(20, 0))
    a.emit(P.w_mov_imm(21, 0))
    a.emit(P.w_mov_imm(22, 0x80000))

    a.label("head_loop")
    a.emit(P.w_mov_raml2reg(27, XR_MACC_PTR)); a.emit(P.w_add(27, 27, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 27))
    a.emit(P.w_mov_raml2reg(27, XR_MP_PTR)); a.emit(P.w_add(27, 27, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(24, 27))
    a.emit(P.w_mov_raml2reg(27, XR_LACC_PTR)); a.emit(P.w_add(27, 27, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(25, 27))
    a.emit(P.w_mov_raml2reg(27, XR_LP_PTR)); a.emit(P.w_add(27, 27, 20, P.TY_U32))
    a.emit(P.w_mov_rram2reg(26, 27))

    a.emit(P.w_cmp(23, 24, P.CMP_LT, P.TY_U32))
    a.jc("cur_gt_old")
    a.emit(P.w_mov_reg(27, 23))
    a.emit(P.w_sub(28, 23, 24, P.TY_S32))
    a.emit(P.w_mov_imm(5, 0))
    a.jmp("have_diff")

    a.label("cur_gt_old")
    a.emit(P.w_mov_reg(27, 24))
    a.emit(P.w_sub(28, 24, 23, P.TY_S32))
    a.emit(P.w_mov_imm(5, 1))

    a.label("have_diff")
    a.emit(P.w_cmp(28, 19, P.CMP_LT, P.TY_U32))
    a.jc("diff_clamped")
    a.emit(P.w_mov_reg(28, 19))
    a.label("diff_clamped")

    a.emit(P.w_cvt_s32_f16(28, 28, exp=8))
    a.emit(P.w_neg_f16(28, 28))

    a.emit(P.w_vsemad_f16(18, 21, 15, 17, 28))
    a.emit(P.w_bar())
    a.emit(P.w_vexp_f16(18, 18, 17, tail_xt=16))
    a.emit(P.w_bar())
    a.emit(P.w_vmax_f16(11, 18, 17, xm_mode=4))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_V, 2))
    a.emit(P.w_ewait(P.PIPE_S, 2))

    a.emit(P.w_cvt_f16_s32(28, 9, exp=12))

    a.emit(P.w_mov_imm(23, 0x100000))
    a.emit(P.w_cmpi(5, 0, P.CMP_NE, P.TY_U32))
    a.jc("scale_old")

    a.emit(P.w_mov_reg(6, 25))
    a.emit(P.w_cmp(26, 23, P.CMP_LT, P.TY_U32))
    a.jc("sc_cur_fast")
    a.emit(P.w_shri(7, 26, 4, P.TY_U32))
    a.emit(P.w_mul(7, 7, 28, P.TY_U32))
    a.emit(P.w_addi(7, 7, 128, P.TY_U32))
    a.emit(P.w_shri(7, 7, 8, P.TY_U32))
    a.jmp("have_ls")
    a.label("sc_cur_fast")
    a.emit(P.w_mul(7, 26, 28, P.TY_U32))
    a.emit(P.w_addi(7, 7, 2048, P.TY_U32))
    a.emit(P.w_shri(7, 7, 12, P.TY_U32))
    a.jmp("have_ls")

    a.label("scale_old")
    a.emit(P.w_mov_reg(7, 26))
    a.emit(P.w_cmp(25, 23, P.CMP_LT, P.TY_U32))
    a.jc("sc_old_fast")
    a.emit(P.w_shri(6, 25, 4, P.TY_U32))
    a.emit(P.w_mul(6, 6, 28, P.TY_U32))
    a.emit(P.w_addi(6, 6, 128, P.TY_U32))
    a.emit(P.w_shri(6, 6, 8, P.TY_U32))
    a.jmp("have_ls")
    a.label("sc_old_fast")
    a.emit(P.w_mul(6, 25, 28, P.TY_U32))
    a.emit(P.w_addi(6, 6, 2048, P.TY_U32))
    a.emit(P.w_shri(6, 6, 12, P.TY_U32))

    a.label("have_ls")
    a.emit(P.w_add(7, 6, 7, P.TY_U32))
    a.emit(P.w_cmpi(7, 0, P.CMP_NE, P.TY_U32))
    a.jc("lnew_nz")
    a.emit(P.w_mov_imm(7, 1))
    a.label("lnew_nz")
    a.emit(P.w_mov_raml2reg(23, XR_MACC_PTR)); a.emit(P.w_add(23, 23, 20, P.TY_U32))
    a.emit(P.w_mov_reg2ram(23, 27))
    a.emit(P.w_mov_raml2reg(23, XR_LACC_PTR)); a.emit(P.w_add(23, 23, 20, P.TY_U32))
    a.emit(P.w_mov_reg2ram(23, 7))

    a.emit(P.w_mov_imm(23, 0x80000))
    a.emit(P.w_cmp(7, 23, P.CMP_LT, P.TY_U32))
    a.jc("div_noshift")
    a.emit(P.w_shri(6, 6, 4, P.TY_U32))
    a.emit(P.w_shri(7, 7, 4, P.TY_U32))
    a.label("div_noshift")
    a.emit(P.w_shli(24, 6, 12))
    a.emit(P.w_shri(25, 7, 1, P.TY_U32))
    a.emit(P.w_add(24, 24, 25, P.TY_U32))
    a.emit(P.w_div(28, 25, 24, 7, P.TY_U32))
    a.emit(P.w_mov_imm(5, 4096))
    a.emit(P.w_sub(5, 5, 28, P.TY_S32))
    a.emit(P.w_cvt_s32_f16(28, 28, exp=12))
    a.emit(P.w_cvt_s32_f16(5, 5, exp=12))

    a.emit(P.w_vsemad_f16(21, 21, 28, 16, 15))
    a.emit(P.w_vsemad_f16(22, 22, 5, 16, 15))
    a.emit(P.w_bar())

    a.emit(P.w_addi(20, 20, 4, P.TY_U32))
    a.emit(P.w_addi(21, 21, 256, P.TY_U32))
    a.emit(P.w_addi(22, 22, 256, P.TY_U32))
    a.emit(P.w_cmpi(20, 64, P.CMP_LT, P.TY_U32))
    a.jc("head_loop")

    # 5) Store merged [16, 128] S16 -> XR_T0 (TEMP_OP_BATCH+g*4096 on final page) or XR_T1 (TEMP_OACC_BATCH+g*4096)
    a.label("merge_store")
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(21, XR_LAST_P))
    a.emit(P.w_mov_raml2reg(11, XR_T0))
    a.emit(P.w_cmp(20, 21, P.CMP_EQ, P.TY_U32))
    a.jc("dst_ready")
    a.emit(P.w_mov_raml2reg(11, XR_T1))
    a.label("dst_ready")

    a.emit(P.w_mov_imm(4, 2048))
    a.emit(P.w_mov_imm(12, 0xA0000000))
    a.emit(P.w_mov_imm(13, 0x28000000))
    a.emit(P.w_mov_imm(15, 0x28080000))
    a.emit(P.w_vvasltc(12, 13, 15, 4, mask_en=0))
    a.emit(P.w_dstr(P.BASE_TEMP, 11, src_udt=0))
    a.emit(P.w_enew(1))
    a.emit(P.w_eset(P.PIPE_V, 1))
    a.emit(P.w_ewait(P.PIPE_UBM, 1))

    for bg in range(4):
        a.emit(P.w_frvbg(P.PIPE_V, bg))
    for pipe in (P.PIPE_XR, P.PIPE_DLD, P.PIPE_DST, P.PIPE_UBM, P.PIPE_V):
        a.emit(P.w_enew(0))
        a.emit(P.w_eset(pipe, 0))
        a.emit(P.w_ewait(P.PIPE_S, 0))
    a.emit(P.w_fset(P.PIPE_DST, 31, 1))
    a.emit(P.w_fset(P.PIPE_DST, 31, 0))
    return a.finish()


def emit_merge_16_loop(out: List[int], merge_glp_off: int) -> None:
    """Loop Online-Softmax Merge 16 times over g=0..15 (abg=64 == 0 mod 8).
    Fast-path: skips entire loop when active_pages == 1 (leaves TEMP_OP_BATCH untouched & bit-exact)!"""
    skip_idx = len(out)
    # Placeholder 3-word guard: if active_pages == 1, jump past loop!
    out.extend([
        P.w_mov_raml2reg(20, XR_CTRL),
        P.w_cmpi(20, 1, P.CMP_EQ, P.TY_U32),
        P.w_nop(),  # patched to jc(end_of_merge)
    ])

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 4096, P.TY_U32))
    la.emit(P.w_addi(22, 21, TEMP_OP_BATCH, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, TEMP_OACC_BATCH, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 22))
    la.emit(P.w_muli(21, 20, 64, P.TY_U32))
    la.emit(P.w_addi(22, 21, XR_MP, P.TY_U32));   la.emit(P.w_mov_reg2raml(XR_MP_PTR, 22))
    la.emit(P.w_addi(22, 21, XR_LP, P.TY_U32));   la.emit(P.w_mov_reg2raml(XR_LP_PTR, 22))
    la.emit(P.w_addi(22, 21, XR_MACC, P.TY_U32)); la.emit(P.w_mov_reg2raml(XR_MACC_PTR, 22))
    la.emit(P.w_addi(22, 21, XR_LACC, P.TY_U32)); la.emit(P.w_mov_reg2raml(XR_LACC_PTR, 22))
    out.extend(la.finish())

    out.extend(build_merge_node_b16(len(out), merge_glp_off))

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())

    out[skip_idx + 2] = P.w_jc(len(out) * P.WORD)


def emit_kvout_16_loop(
    out: List[int],
    append_ph,
    kvout_words: Sequence[int],
    orig_ph: bytes,
    src_temp_base: int,
    xr_out_lo: int,
    xr_out_hi: int,
    tag: str,
) -> None:
    """Loop N757_kout / N762_vout (106w, abg=1) 16 times over 12,288 B S16 chunks, patched to write
    RAW IEEE-754 FP16 directly to host out[0]/out[1] (16 * 12,288 = 196,608 B = [48, 16, 128] FP16,
    abg=16 == 0 mod 8) — ZERO ARM CPU FP32->FP16 conversion!"""
    assert len(kvout_words) == 106
    assert not any((x & 0x7F) in (0x24, 0x25, 0x26) for x in kvout_words)
    old_glp = (kvout_words[3] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 528])
    assert struct.unpack_from("<I", blob, 0xD0)[0] == 0x00000003
    assert struct.unpack_from("<I", blob, 0xD8)[0] == 0x0000000D
    # Disable FP16->FP32 widen in dstr and set contiguous [48, 128] FP16 (0x0A) stride!
    struct.pack_into("<2I", blob, 0xD0, 0x00000000, 0x00000000)
    struct.pack_into("<2I", blob, 0xD8, *_encode_2d_stride(48, 128, 0x0A))
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 12288, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T1, 21))                 # host out offset = c * 12,288 B (FP16!)
    la.emit(P.w_addi(21, 21, src_temp_base, P.TY_U32))
    la.emit(P.w_mov_reg2raml(XR_T0, 21))                 # TEMP S16 offset = src + c * 12,288 B
    out.extend(la.finish())

    w = list(kvout_words)
    w[3] = P.w_mov_imm(1, new_glp)
    w[40] = P.w_mov_raml2reg(0, XR_T0)
    # Skip [41..56) (which dynamically overwrote dst glp[2] with FP32 stride 0x0d!)
    # and replace [56..60) with spr15/19 = out_base + c * 12,288 B!
    a_spr = P.AsmBuilder(len(out) + 41)
    a_spr.emit(P.w_mov_raml2reg(20, XR_T1))
    a_spr.emit_add64_spr15_19(xr_out_lo, xr_out_hi, x_off=20, x_lo=21, x_hi=22, x_base=23, tag=tag)
    out.extend(w[:41] + a_spr.finish() + w[60:])

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def emit_l23_post_16_loop(
    out: List[int],
    append_ph,
    post_words_138: Sequence[int],
    orig_ph: bytes,
    in0_row_base: int,
    in1_row_base: int,
) -> None:
    """Loop N775 fused final Add + FP32 export ([0..138), abg=8) 16 times over b=0..15 (abg=128 == 0 mod 8).
    Reads contiguous [C=1, H=1, W=1536] FP16 from in0_row_base + b*3072 & in1_row_base + b*3072,
    writes [1, 1536, 1, 1] FP32 to out[2] + b*24576!"""
    assert len(post_words_138) == 138
    assert not any((x & 0x7F) in (0x24, 0x25, 0x26) for x in post_words_138)
    old_glp = (post_words_138[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    assert struct.unpack_from("<2I", blob, 0x00) == (0x00000001, 0x00000106)
    assert struct.unpack_from("<I",  blob, 0x30)[0] == 0x0100010A
    struct.pack_into("<2I", blob, 0x00, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x30, 0xC000C00A, 0x00000000)
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0))
    init.emit(P.w_mov_reg2raml(XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, XR_B))
    la.emit(P.w_muli(21, 20, 3072, P.TY_U32))
    la.emit(P.w_addi(22, 21, in0_row_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(XR_T0, 22))
    la.emit(P.w_addi(22, 21, in1_row_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(XR_T1, 22))
    la.emit(P.w_muli(22, 20, 24576, P.TY_U32));        la.emit(P.w_mov_reg2raml(XR_T2, 22))
    out.extend(la.finish())

    w = list(post_words_138)
    w[10] = P.w_mov_imm(5, new_glp)
    w[42] = P.w_mov_raml2reg(4, XR_T0)
    w[43] = P.w_mov_raml2reg(5, XR_T1)
    a_spr = P.AsmBuilder(len(out) + 84)
    a_spr.emit(P.w_mov_raml2reg(20, XR_T2))
    a_spr.emit_add64_spr15_19(XR_OUT2_LO, XR_OUT2_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="l23_out2")
    out.extend(w[:84] + a_spr.finish() + w[88:])

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_B))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_B, 20))
    lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_upfront_inputs(
    out: List[int],
    append_ph,
    W24: Sequence[int],
    s1_24: Sequence[int],
    ph24: bytes,
    n04_tmpl: Sequence[int],
    ph_n04: bytes,
) -> None:
    """Upfront input preprocessing (total abg = 16 + 6 + 16 + 16 + 2 = 56 == 0 mod 8!):
      - Save all in[0..4] and out[0..2] physical bases to XRAM.
      - Loop b=0..15: N00 (in[0]+b*24576 -> TEMP_H_ROW+b*3072, [1,1,1,1536] S16) (abg=16)
      - Transpose TEMP_H_ROW[16,1536] -> TEMP_H_16[1536,16] (abg=6)
      - Loop b=0..15: N13_rope (in[2]+b*65536 -> TEMP_ROPE_B+b*16384) (abg=16)
      - Loop b=0..15: N12_mask (in[1]+b*4096 -> TEMP_TMASK_B+b*2048) (abg=16)
      - 1x N12_hmask (bumped abg=2): load page_ctrl (288B -> XR_CTRL), compute last_p & tail offs,
        preprocess hist_mask (k_pool+4096 -> TEMP_HMASK)!
    """
    a = P.AsmBuilder(len(out))
    for src_xr, dst_xr in (
        (0x120, XR_IN0_LO), (0x124, XR_IN0_HI),
        (0x128, XR_IN1_LO), (0x12C, XR_IN1_HI),
        (0x130, XR_IN2_LO), (0x134, XR_IN2_HI),
        (0x138, XR_K_LO),   (0x13C, XR_K_HI),
        (0x140, XR_V_LO),   (0x144, XR_V_HI),
        (0x148, XR_OUT0_LO),(0x14C, XR_OUT0_HI),
        (0x150, XR_OUT1_LO),(0x154, XR_OUT1_HI),
        (0x158, XR_OUT2_LO),(0x15C, XR_OUT2_HI),
    ):
        a.emit(P.w_mov_raml2reg(4, src_xr))
        a.emit(P.w_mov_reg2raml(dst_xr, 4))
    out.extend(a.finish())

    def _emit_90w_loop(node_k: int, xr_lo: int, xr_hi: int, in_step: int, out_base: int, out_step: int, glp_override: bytes | None = None):
        ws = list(W24[s1_24[node_k]:s1_24[node_k + 1]])
        assert len(ws) == 90
        if glp_override is not None:
            goff = append_ph(glp_override)
            ws[9] = P.w_mov_imm(5, goff)
        init = P.AsmBuilder(len(out))
        init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(XR_B, 20))
        out.extend(init.finish())
        ls = len(out)
        la = P.AsmBuilder(ls)
        la.emit(P.w_mov_raml2reg(20, XR_B))
        la.emit(P.w_muli(21, 20, in_step, P.TY_U32)); la.emit(P.w_mov_reg2raml(XR_T0, 21))
        la.emit(P.w_muli(22, 20, out_step, P.TY_U32)); la.emit(P.w_addi(22, 22, out_base, P.TY_U32))
        la.emit(P.w_mov_reg2raml(XR_T1, 22))
        out.extend(la.finish())
        w = list(ws)
        w[7] = P.w_mov_raml2reg(3, XR_T1)
        a_spr = P.AsmBuilder(len(out) + 50)
        a_spr.emit(P.w_mov_raml2reg(5, XR_T0))
        a_spr.emit_add64_spr15_19(xr_lo, xr_hi, x_off=5, x_lo=4, x_hi=6, x_base=7, tag=f"in_n{node_k}")
        out.extend(w[:50] + a_spr.finish() + w[54:])
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(XR_B, 20))
        lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
        out.extend(lt.finish())

    # 1) N00 hidden: patch dst GLP -> [C=1, H=1, W=1536] contiguous 3072 B S16!
    n00_g = (W24[s1_24[0] + 9] >> 31) & 0xFFFFFFFF
    g00 = bytearray(ph24[n00_g : n00_g + 240])
    struct.pack_into("<2I", g00, 0xC8, 0x01000600, 0x00000100)
    struct.pack_into("<2I", g00, 0xD8, 0xC000C008, 0x00000000)
    _emit_90w_loop(0, XR_IN0_LO, XR_IN0_HI, 24576, TEMP_H_ROW, 3072, glp_override=bytes(g00))
    emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n04, 1536, TEMP_H_ROW, TEMP_H_16, tile_w=256, dtype=0x08)

    # 2) N13 rope_r: in[2] + b*65536 -> TEMP_ROPE_B + b*16384 (abg = 16)
    _emit_90w_loop(13, XR_IN2_LO, XR_IN2_HI, 65536, TEMP_ROPE_B, 16384)

    # 3) N12 tail_mask: in[1] + b*4096 -> TEMP_TMASK_B + b*2048 (abg = 16)
    _emit_90w_loop(12, XR_IN1_LO, XR_IN1_HI, 4096, TEMP_TMASK_B, 2048)

    # 4) 1x N12_hmask (bumped abg=2 -> 6+2 = 8 mod 8!): load page_ctrl (288B) + preprocess hist_mask -> TEMP_HMASK
    w12 = list(W24[s1_24[12]:s1_24[13]])
    w12[7] = P.w_mov_imm(3, TEMP_HMASK)
    a12 = P.AsmBuilder(len(out) + 50)
    a12.emit(P.w_mov_raml2reg(4, XR_K_LO)); a12.emit(P.w_mov_reg2spr(15, 4))
    a12.emit(P.w_mov_raml2reg(4, XR_K_HI)); a12.emit(P.w_mov_reg2spr(19, 4))
    a12.emit(P.w_mov_imm(20, XR_CTRL)); a12.emit(P.w_mov_imm(21, 0)); a12.emit(P.w_mov_imm(22, 288))
    a12.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
    a12.emit(P.w_enew(7)); a12.emit(P.w_eset(P.PIPE_XR, 7)); a12.emit(P.w_ewait(P.PIPE_S, 7))
    a12.emit(P.w_mov_raml2reg(20, XR_CTRL))
    a12.emit(P.w_subi(20, 20, 1, P.TY_U32))
    a12.emit(P.w_mov_reg2raml(XR_LAST_P, 20))
    a12.emit(P.w_mov_raml2reg(20, XR_TAIL_LEN))
    a12.emit(P.w_muli(20, 20, 128, P.TY_U32))
    a12.emit(P.w_addi(21, 20, TEMP_K_S8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(XR_TAIL_K_OFF, 21))
    a12.emit(P.w_addi(21, 20, TEMP_V_S8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(XR_TAIL_V_OFF, 21))
    a12.emit(P.w_mov_imm(1, 4096))
    w12_h = _bump_abg(w12[:50] + a12.finish() + w12[59:], 2)
    out.extend(w12_h)


def _locate_layer_nodes(W: Sequence[int], starts: Sequence[int]) -> List[dict]:
    """Locate every semantic node index across all 24 layers of decode.om with strict length checks."""
    def nlen(k: int) -> int:
        return (starts[k + 1] if k + 1 < len(starts) else len(W)) - starts[k]

    rms_idx = [k for k in range(len(starts)) if nlen(k) == 299]
    assert len(rms_idx) == 48

    layers: List[dict] = []
    for L in range(24):
        r0 = rms_idx[2 * L]
        r1 = rms_idx[2 * L + 1]
        d: dict = {"L": L, "rms0": r0, "rms1": r1}
        if L == 0:
            d.update({
                "pre_scale": 1, "quant0": 3,
                "q_proj": 4, "k_proj": 6, "v_proj": 8,
                "v_quant": 10, "v_exp": 11,
                "rope_q": 14, "rope_k": 15,
                "k_quant": 16, "k_exp": 17,
                "k_app": 19, "qk": 20, "scale": 21, "maskadd": 22, "softmax": 23,
                "v_app": 25, "pv": 26,
                "o_proj": 28, "add_mid": 29, "mid_scale": 30,
                "quant1": 32, "gate": 33, "silu": 34, "up": 35, "mul": 36, "down": 37,
                "add_end": 38,
            })
        else:
            # Uniform L01..L23 layout (except L19 has no v_exp, L23 has N757/N762 kout/vout and N775 post!)
            d["quant0"] = r0 + 1
            d["q_proj"] = r0 + 2
            d["rope_q"] = r0 + 4
            d["k_proj"] = r0 + 5
            d["rope_k"] = r0 + 7
            d["k_quant"] = r0 + 8
            d["k_app"] = r0 + 9
            d["qk"] = r0 + 10
            d["scale"] = r0 + 11
            d["maskadd"] = r0 + 12
            d["softmax"] = r0 + 13
            d["k_exp"] = r0 + 14
            cur = r0 + 15
            if L == 23:
                d["k_out"] = cur; cur += 1
            d["v_proj"] = cur; cur += 1
            cur += 1  # v_resh (69w)
            d["v_quant"] = cur; cur += 1
            if L != 19:
                d["v_exp"] = cur; cur += 1
            else:
                d["v_exp"] = None
            if L == 23:
                d["v_out"] = cur; cur += 1
            d["v_app"] = cur; cur += 1
            d["pv"] = cur; cur += 1
            cur += 1  # reshape_ctx (69w)
            d["o_proj"] = cur; cur += 1
            d["add_mid"] = cur; cur += 1
            assert cur == r1, f"L{L}: expected rms1={r1}, got {cur}"
            d["quant1"] = r1 + 1
            d["gate"] = r1 + 2
            d["silu"] = r1 + 3
            d["up"] = r1 + 4
            d["mul"] = r1 + 5
            d["down"] = r1 + 6
            d["add_end"] = (r1 + 7) if L < 23 else None
            if L == 23:
                d["post"] = r1 + 7

        # Strict length assertions for every semantic role
        expected = {
            "rms0": 299, "rms1": 299, "quant0": 67, "quant1": 67,
            "q_proj": 177, "k_proj": 177, "v_proj": 177, "o_proj": 177,
            "rope_q": 329, "rope_k": 329, "k_quant": 67, "v_quant": 67,
            "k_exp": 71, "k_app": 118, "v_app": 118, "qk": 450,
            "scale": 88, "maskadd": 124, "softmax": 112, "pv": 532,
            "add_mid": 99, "gate": 157, "silu": 70, "up": 177, "mul": 101, "down": 177,
        }
        for key, elen in expected.items():
            assert nlen(d[key]) == elen, f"L{L} {key}=N{d[key]} len={nlen(d[key])} != {elen}"
        if d.get("v_exp") is not None:
            assert nlen(d["v_exp"]) == 71
        if d.get("add_end") is not None:
            assert nlen(d["add_end"]) == 95
        if L == 0:
            assert nlen(d["pre_scale"]) == 83 and nlen(d["mid_scale"]) == 83
        if L == 23:
            assert nlen(d["k_out"]) == 106 and nlen(d["v_out"]) == 106 and nlen(d["post"]) == 186
        layers.append(d)
    return layers


def compile_b16_paged16k(
    donor_om: Path | str = N24.DONOR_N24_OM,
    output_om: Path | str | None = None,
) -> Path:
    """Compile full 24-layer decode.om into Weight-Shared Batch-16 Paged Prefill OM."""
    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    assert len(W) == 122624, f"Unexpected decode.om word count: {len(W)}"

    # Load Merge GLP & 2D transpose template (N04 = 69w) from layer0_ctx256 donor
    _, ph_n1, _, _, wb_n1 = P.writer.decompose(str(N24.DONOR_N1_OM))
    W_n1 = [struct.unpack("<Q", b)[0] for b in wb_n1]
    s_n1 = [i for i, w in enumerate(W_n1) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    n04_tmpl = W_n1[s_n1[4]:s_n1[5]]
    assert len(n04_tmpl) == 69

    new_ph = bytearray(ph)
    assert len(new_ph) % 16 == 0

    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            rem = len(new_ph) % 16
            if rem:
                new_ph.extend(b"\x00" * (16 - rem))
        return off

    merge_glp_off = append_ph(N24._make_merge_glp(ph_n1))
    k1l_glp_off = append_ph(N24._make_1layer_kv_glp(ph, N24.PH_DEC_KCACHE_GLP))
    v1l_glp_off = append_ph(N24._make_1layer_kv_glp(ph, N24.PH_DEC_VCACHE_GLP))

    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))

    layers = _locate_layer_nodes(W, starts)

    out: List[int] = []
    gmap: Dict[int, int] = {}

    # 0) Prologue [0..48) — deferred global branch relocation until epilogue is mapped
    assert starts[0] == 48
    for k in range(starts[0]):
        gmap[k] = k
    out.extend(W[0:starts[0]])
    gmap[starts[0]] = len(out)  # batch-loop back-edge target!

    # 1) Upfront input preprocessing (abg = 56 == 0 mod 8)
    _emit_upfront_inputs(out, append_ph, W, starts, ph, n04_tmpl, ph_n1)

    # 2) All 24 transformer layers (L00..L23)
    for d in layers:
        L = d["L"]

        # --- STAGE 1: Pre-Attention RMSNorm + Quant + Q/K/V Projections + Transpose + RoPE + KV Quant/Export ---
        if L == 0:
            s, e = nrange(d["pre_scale"])
            go = append_ph(b"")
            pw, pb = patch_scale83_W16(W[s:e], s, ph, TEMP_H_16, TEMP_H_16_F, go, len(out))
            append_ph(pb)
            out.extend(pw)
            rms0_src = TEMP_H_16_F
        else:
            rms0_src = TEMP_H_16

        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1536, rms0_src, TEMP_H_ROW, tile_h=256)
        s, e = nrange(d["rms0"])
        emit_rmsnorm_16_loop(out, append_ph, W[s:e], s, ph, TEMP_H_ROW, TEMP_N_ROW)
        emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1536, TEMP_N_ROW, TEMP_N_16, tile_w=256)

        s, e = nrange(d["quant0"])
        go = append_ph(b"")
        qw, qb = patch_quant67_W16(W[s:e], ph, TEMP_N_16, TEMP_X16, go)
        append_ph(qb); out.extend(qw)

        # Q, K, V projections (bump q_proj abg: 6 on L00, 7 on L01..L23 -> prefix == 0 mod 8!)
        q_abg = 6 if L == 0 else 7
        for role, dst_t, abg in (("q_proj", TEMP_Q16, q_abg), ("k_proj", TEMP_K16, 3), ("v_proj", TEMP_V16, 3)):
            s, e = nrange(d[role])
            go = append_ph(b"")
            cw, cb = patch_conv177_W16(W[s:e], ph, TEMP_X16, dst_t, go, len(out), abg=abg)
            append_ph(cb); out.extend(cw)

        # Transpose Q, K, V per kv-head half so layout is exact [kv=2, b=16, ...]!
        # Q: kv0 [1024,16]->[16,1024] + kv1 [1024,16]->[16,1024] (4+4 = 8 tiles)
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1024, TEMP_Q16,         TEMP_Q_KV,         tile_h=256)
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1024, TEMP_Q16 + 32768, TEMP_Q_KV + 32768, tile_h=256)
        # K: kv0 [128,16]->[16,128] + kv1 [128,16]->[16,128] (1+1 = 2 tiles)
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 128, TEMP_K16,        TEMP_K_H,        tile_h=128)
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 128, TEMP_K16 + 4096, TEMP_K_H + 4096, tile_h=128)
        # V: on L19 write directly into TEMP_VALL_S16 + 19*8192 (since L19 has no v_exp!)
        v_h_dst = (TEMP_VALL_S16 + L * 8192) if d["v_exp"] is None else TEMP_V_H
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 128, TEMP_V16,        v_h_dst,        tile_h=128)
        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 128, TEMP_V16 + 4096, v_h_dst + 4096, tile_h=128)

        # RoPE loop b=0..15: RoPE_Q(kv0, 8h) + RoPE_Q(kv1, 8h) + RoPE_K(2h, stride=4096) (16*9 = 144 == 0 mod 8!)
        r_init = P.AsmBuilder(len(out))
        r_init.emit(P.w_mov_imm(20, 0)); r_init.emit(P.w_mov_reg2raml(XR_B, 20))
        out.extend(r_init.finish())

        r_ls = len(out)
        ra = P.AsmBuilder(r_ls)
        ra.emit(P.w_mov_raml2reg(20, XR_B))
        ra.emit(P.w_muli(21, 20, 16384, P.TY_U32)); ra.emit(P.w_addi(21, 21, TEMP_ROPE_B, P.TY_U32)); ra.emit(P.w_mov_reg2raml(XR_T4, 21))
        ra.emit(P.w_muli(21, 20, 2048, P.TY_U32))
        ra.emit(P.w_addi(22, 21, TEMP_Q_KV, P.TY_U32));    ra.emit(P.w_mov_reg2raml(XR_T0, 22))
        ra.emit(P.w_addi(22, 21, TEMP_Q_BATCH, P.TY_U32)); ra.emit(P.w_mov_reg2raml(XR_T1, 22))
        ra.emit(P.w_addi(22, 21, TEMP_Q_KV + 32768, P.TY_U32));    ra.emit(P.w_mov_reg2raml(XR_T2, 22))
        ra.emit(P.w_addi(22, 21, TEMP_Q_BATCH + 32768, P.TY_U32)); ra.emit(P.w_mov_reg2raml(XR_T3, 22))
        out.extend(ra.finish())

        sq, eq = nrange(d["rope_q"])
        out.extend(patch_rope329(W[sq:eq], sq, len(out), XR_T0, XR_T4, XR_T1, n_heads=8, head_stride=256))
        out.extend(patch_rope329(W[sq:eq], sq, len(out), XR_T2, XR_T4, XR_T3, n_heads=8, head_stride=256))

        rak = P.AsmBuilder(len(out))
        rak.emit(P.w_mov_raml2reg(20, XR_B))
        rak.emit(P.w_muli(21, 20, 256, P.TY_U32))
        rak.emit(P.w_addi(22, 21, TEMP_K_H, P.TY_U32));    rak.emit(P.w_mov_reg2raml(XR_T0, 22))
        rak.emit(P.w_addi(22, 21, TEMP_KROT_H, P.TY_U32)); rak.emit(P.w_mov_reg2raml(XR_T1, 22))
        out.extend(rak.finish())

        sk, ek = nrange(d["rope_k"])
        out.extend(patch_rope329(W[sk:ek], sk, len(out), XR_T0, XR_T4, XR_T1, n_heads=2, head_stride=4096))

        r_lt = P.AsmBuilder(len(out))
        r_lt.emit(P.w_mov_raml2reg(20, XR_B)); r_lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); r_lt.emit(P.w_mov_reg2raml(XR_B, 20))
        r_lt.emit(P.w_cmpi(20, B, P.CMP_LT, P.TY_U32)); r_lt.emit(P.w_jc(r_ls * P.WORD))
        out.extend(r_lt.finish())

        # K/V quant (67w -> [2, 16, 128]) & K/V common-scale export (71w -> TEMP_KALL_S16/TEMP_VALL_S16 + L*8192)
        s, e = nrange(d["k_quant"])
        go = append_ph(b"")
        kw, kb = patch_kv_quant67_b16(W[s:e], ph, TEMP_KROT_H, TEMP_KQ_H, go)
        append_ph(kb); out.extend(kw)

        s, e = nrange(d["v_quant"])
        go = append_ph(b"")
        vw, vb = patch_kv_quant67_b16(W[s:e], ph, v_h_dst, TEMP_VQ_H, go)
        append_ph(vb); out.extend(vw)

        s, e = nrange(d["k_exp"])
        go = append_ph(b"")
        kew, keb = patch_kv_export71_b16_to_temp(W[s:e], ph, TEMP_KROT_H, TEMP_KALL_S16 + L * 8192, go)
        append_ph(keb); out.extend(kew)

        if d["v_exp"] is not None:
            s, e = nrange(d["v_exp"])
            go = append_ph(b"")
            vew, veb = patch_kv_export71_b16_to_temp(W[s:e], ph, TEMP_V_H, TEMP_VALL_S16 + L * 8192, go)
            append_ph(veb); out.extend(vew)

        # --- STAGE 2: Batched Paged Causal Attention Loop (p = 0..active_pages-1, abg = 128 or 192 == 0 mod 8!) ---
        lp_init = P.AsmBuilder(len(out))
        lp_init.emit(P.w_mov_imm(20, 0)); lp_init.emit(P.w_mov_reg2raml(XR_P, 20))
        out.extend(lp_init.finish())

        loop_head = len(out)
        lh = P.AsmBuilder(loop_head)
        lh.emit(P.w_mov_raml2reg(20, XR_P))
        lh.emit(P.w_muli(21, 20, 4, P.TY_U32))
        lh.emit(P.w_addi(21, 21, XR_CTRL + 8, P.TY_U32))
        lh.emit(P.w_mov_rram2reg(22, 21))
        lh.emit(P.w_mov_raml2reg(23, XR_CTRL + 4))
        lh.emit(P.w_mul(24, 22, 23, P.TY_U32))
        if L > 0:
            lh.emit(P.w_addi(24, 24, L * LAYER_KV_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(XR_V_OFF, 24))
        lh.emit(P.w_addi(25, 24, K_POOL_HDR_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(XR_K_OFF, 25))
        out.extend(lh.finish())

        # 2.1 Load 1-layer K & V page (abg = 4 + 8 = 12; keeps QK at unmodified abg=4 -> page loop == 128 or 192 == 0 mod 8!)
        out.extend(N24._build_1layer_kv_load_node(len(out), k1l_glp_off, 0x16C, XR_K_LO, XR_K_HI, XR_K_OFF, TEMP_KSLOT, f"bkL{L}"))
        out.extend(_bump_abg(N24._build_1layer_kv_load_node(len(out), v1l_glp_off, 0x170, XR_V_LO, XR_V_HI, XR_V_OFF, TEMP_VSLOT, f"bvL{L}"), 8))

        # 2.2 Convert K/V page FP16->S8 + scatter 16 new tokens at tail_len on tail page (abg = 2 + 2)
        s, e = nrange(d["k_app"])
        g1 = append_ph(b""); g2 = g1 + 432
        kaw, kb1, kb2 = patch_kv_append118_b16(W[s:e], ph, TEMP_KSLOT, TEMP_KQ_H, TEMP_K_S8, XR_TAIL_K_OFF, g1, g2, len(out))
        append_ph(kb1); append_ph(kb2); out.extend(kaw)

        s, e = nrange(d["v_app"])
        g1 = append_ph(b""); g2 = g1 + 432
        vaw, vb1, vb2 = patch_kv_append118_b16(W[s:e], ph, TEMP_VSLOT, TEMP_VQ_H, TEMP_V_S8, XR_TAIL_V_OFF, g1, g2, len(out))
        append_ph(vb1); append_ph(vb2); out.extend(vaw)

        # 2.3 QK M=128 (abg = 4, unmodified!)
        s, e = nrange(d["qk"])
        go = append_ph(b"")
        qkw, qkb = patch_qk_M128(W[s:e], ph, s, len(out), TEMP_Q_BATCH, TEMP_K_S8, TEMP_S_BATCH, go, abg=4)
        append_ph(qkb); out.extend(qkw)

        # 2.4 Scale x 16 (abg = 16)
        s, e = nrange(d["scale"])
        emit_scale_16_loop(out, W[s:e], TEMP_S_BATCH, TEMP_S1_BATCH)

        # 2.5 MaskAdd x 16 (abg = 64)
        s, e = nrange(d["maskadd"])
        emit_maskadd_16_loop(out, append_ph, W[s:e], ph, TEMP_S1_BATCH, TEMP_S2_BATCH)

        # 2.6 Instrumented Softmax x 16 (abg = 16)
        s, e = nrange(d["softmax"])
        emit_softmax_16_loop(out, W[s:e], TEMP_S2_BATCH, TEMP_P_BATCH)

        # 2.7 PV M=64 x 2 (abg = 6 + 6 = 12)
        s, e = nrange(d["pv"])
        go = append_ph(b"")
        pvw0, pvb = patch_pv_M64(W[s:e], ph, s, len(out), TEMP_P_BATCH, TEMP_V_S8, TEMP_OP_BATCH, go)
        append_ph(pvb); out.extend(pvw0)
        pvw1, _ = patch_pv_M64(W[s:e], ph, s, len(out), TEMP_P_BATCH + 131072, TEMP_V_S8, TEMP_OP_BATCH + 16384, go)
        out.extend(pvw1)

        # 2.8 Online-Softmax Merge x 16 (abg = 64; skipped on active_pages == 1!)
        emit_merge_16_loop(out, merge_glp_off)

        # Loop tail: p += 1; if p < active_pages: jc loop_head
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, XR_P)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(XR_P, 20))
        lt.emit(P.w_mov_raml2reg(21, XR_CTRL)); lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32))
        lt.emit(P.w_jc(loop_head * P.WORD))
        out.extend(lt.finish())

        # --- STAGE 3: Post-Attention Transpose + O_proj + Residual Add + Post-MLP ---
        emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1024, TEMP_OP_BATCH,         TEMP_O16,         tile_w=256)
        emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1024, TEMP_OP_BATCH + 32768, TEMP_O16 + 32768, tile_w=256)

        o_abg = 6 if L == 0 else (7 if L == 23 else 3)
        s, e = nrange(d["o_proj"])
        go = append_ph(b"")
        ow, ob = patch_conv177_W16(W[s:e], ph, TEMP_O16, TEMP_Y16, go, len(out), abg=o_abg)
        append_ph(ob); out.extend(ow)

        # Mid Residual Add: in0 = TEMP_H_16 (residual), in1 = TEMP_Y16 (o_proj) -> TEMP_H_16
        s, e = nrange(d["add_mid"])
        go = append_ph(b"")
        aw, ab = patch_add_W16(W[s:e], s, ph, TEMP_H_16, TEMP_Y16, TEMP_H_16, go, len(out))
        append_ph(ab); out.extend(aw)

        if L == 0:
            s, e = nrange(d["mid_scale"])
            go = append_ph(b"")
            pw, pb = patch_scale83_W16(W[s:e], s, ph, TEMP_H_16, TEMP_H_16_F, go, len(out))
            append_ph(pb); out.extend(pw)
            rms1_src = TEMP_H_16_F
        else:
            rms1_src = TEMP_H_16

        emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1536, rms1_src, TEMP_H_ROW, tile_h=256)
        s, e = nrange(d["rms1"])
        emit_rmsnorm_16_loop(out, append_ph, W[s:e], s, ph, TEMP_H_ROW, TEMP_N_ROW)
        emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1536, TEMP_N_ROW, TEMP_N_16, tile_w=256)

        s, e = nrange(d["quant1"])
        go = append_ph(b"")
        qw, qb = patch_quant67_W16(W[s:e], ph, TEMP_N_16, TEMP_X16, go)
        append_ph(qb); out.extend(qw)

        # Full 5-node MLP: gate+SiLU, up, Mul, down
        sg, eg = nrange(d["gate"])
        ss, es = nrange(d["silu"])
        g_off = append_ph(b""); s_off = g_off + 608
        gw, sw, gb, sb = patch_gate157_silu70_W16(W[sg:eg], W[ss:es], ph, TEMP_X16, TEMP_GATE16, g_off, s_off, len(out))
        append_ph(gb); append_ph(sb); out.extend(gw); out.extend(sw)

        s, e = nrange(d["up"])
        go = append_ph(b"")
        uw, ub = patch_conv177_W16(W[s:e], ph, TEMP_X16, TEMP_UP16, go, len(out), abg=3)
        append_ph(ub); out.extend(uw)

        s, e = nrange(d["mul"])
        go = append_ph(b"")
        mw, mb = patch_mul101_W16(W[s:e], ph, TEMP_GATE16, TEMP_UP16, TEMP_MUL16, go)
        append_ph(mb); out.extend(mw)

        d_abg = 7 if L == 0 else 3
        s, e = nrange(d["down"])
        go = append_ph(b"")
        dw, db = patch_conv177_W16(W[s:e], ph, TEMP_MUL16, TEMP_Y16, go, len(out), abg=d_abg)
        append_ph(db); out.extend(dw)

        if L < 23:
            # Final layer residual add: in0 = TEMP_H_16, in1 = TEMP_Y16 -> TEMP_H_16
            s, e = nrange(d["add_end"])
            go = append_ph(b"")
            aw, ab = patch_add_W16(W[s:e], s, ph, TEMP_H_16, TEMP_Y16, TEMP_H_16, go, len(out))
            append_ph(ab); out.extend(aw)
        else:
            # L23 end: export RAW FP16 K/V [24,2,16,128] (N757/N762 x 16) + final Add+FP32 next_hidden (N775 x 16)!
            sk, ek = nrange(d["k_out"])
            emit_kvout_16_loop(out, append_ph, W[sk:ek], ph, TEMP_KALL_S16, XR_OUT0_LO, XR_OUT0_HI, "kout")
            sv, ev = nrange(d["v_out"])
            emit_kvout_16_loop(out, append_ph, W[sv:ev], ph, TEMP_VALL_S16, XR_OUT1_LO, XR_OUT1_HI, "vout")

            emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1536, TEMP_H_16, TEMP_H_ROW, tile_h=256)
            emit_transpose_c_to_b(out, append_ph, n04_tmpl, ph_n1, 1536, TEMP_Y16,  TEMP_N_ROW, tile_h=256)
            sp, ep = nrange(d["post"])
            emit_l23_post_16_loop(out, append_ph, W[sp : sp + 138], ph, TEMP_H_ROW, TEMP_N_ROW)

            # 3) Original model epilogue [sp+138 .. len(W)) with global branch relocation!
            epi_old = sp + 138
            epi_new = len(out)
            for k in range(epi_old, len(W)):
                gmap[k] = epi_new + (k - epi_old)
            out.extend(P.relocate_slice(W[epi_old:len(W)], epi_old, epi_new, global_target_map=gmap))

    # Re-relocate prologue [0..48) now that epilogue is in gmap!
    out[0:starts[0]] = P.relocate_slice(W[0:starts[0]], 0, 0, global_target_map=gmap)

    if len(out) % 2 != 0:
        out.append(P.w_nop())

    # Pack OM with constant 8.0 MiB TEMP workspace (smaller than shipping 24.64 MiB!)
    om = P.pack_om(
        bytes(new_ph),
        out,
        item,
        NEW_TMP_BUF_SIZE,
        orig_tmp_buf_size=info.tmp_buf_size,
        crc=info.crc or 0,
        rsv2=info.rsv2 or 0,
    )
    dest = Path(output_om) if output_om is not None else Path(
        Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged")) / "prefill_b16_paged16k.om"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(
        f"Compiled {dest}: {len(W):,}w -> {len(out):,}w, "
        f"ph={len(ph):,}->{len(new_ph):,} B (+{len(new_ph)-len(ph):,} B), "
        f"size={len(om):,} B, tmp_buf_size={NEW_TMP_BUF_SIZE:,} B (8.0 MiB!)"
    )
    return dest


if __name__ == "__main__":
    compile_b16_paged16k()
