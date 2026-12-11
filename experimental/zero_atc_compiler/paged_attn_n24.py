#!/usr/bin/env python3
"""Tier-1 Paged Online-Softmax Attention Compiler for Full 24-Layer MiniCPM5 Decode (Page=1023 -> 16K-32K+).

Transforms `release_3handle/models/decode.om` (655 MB, ctx1024, 24 layers, rope_r qualified)
into `decode_paged16k.om`:
  - ZERO increase to tmp_buf_size: stays constant at 25,837,568 B (25.8 MB) for 1K..32K+ tokens!
    (vs 412 MB TEMP required by static C16384 — saves 386 MB MMZ!)
  - Zero Item-descriptor shape hacks: host allocates contiguous k_pool & v_pool MMZ buffers
    and rebinds input 3 (k_cache_all) & input 4 (v_cache_all) via svp_acl_update_data_buffer.
  - Pool layout (PageSize = 1023 past + 1 cur = 1024 tokens, LayerBytes = 2*1023*128*2 = 523,776 B):
      k_pool:
        [0..272)       : page_ctrl = u32 active_pages, u32 page_stride_24, u32 page_table[0..63]
        [4096..8192)   : hist_mask = FP32[1024] (1023 zeros + slot 1023 = -64.0)
        [8192 + pid*page_stride_24 + L*523776]: Layer L's [2, 1023, 128] FP16 K page
      v_pool:
        [pid*page_stride_24 + L*523776]: Layer L's [2, 1023, 128] FP16 V page
  - Replaces the upfront 24-layer k_cache_all/v_cache_all preload (25.1 MB) with per-layer
    paged 1-layer loads (523 KB K + 523 KB V) inside each layer's runtime-bounded page loop
    with native DPICO Online-Softmax Merge (Q8 l + Q12 r/w RNE + positive-u32 m bias).
  - Enforces ALL SS928V100 silicon hardware invariants:
      * Per-layer loop allocbg sum == 4+4+2+4+1+4+1+2+6+4 == 32 == 0 (mod 8) automatically!
      * Removed upfront N018(8)+N024(8) == 16 == 0 (mod 8) -> exact original mod-8 UB ring!
      * active_pages == 1 fast-path: skips Merge dstr for bit-exact match to shipping decode.om!
      * 64-bit carry-safe spr15/spr19 addressing across 4 GiB MMZ boundary!
      * 16-byte instruction stream alignment (even word count) & branch bit63 rules!
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List, Sequence

try:
    from . import pico_isa as P
    from .paged_attn_n1 import DONOR_N1_OM, FP16_256, FP16_INV256, _make_merge_glp
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    from paged_attn_n1 import DONOR_N1_OM, FP16_256, FP16_INV256, _make_merge_glp  # type: ignore[no-redef]

DONOR_N24_OM = Path(os.environ.get("PICO_DONOR_N24_OM", "models/decode.om"))

# Constants matching decode.om (Page = 1023 past + 1 cur = 1024)
PAGE_SLOTS = 1023
LAYER_KV_BYTES = 2 * PAGE_SLOTS * 128 * 2      # 523,776 B per layer per K or V page
PAGE_STRIDE_24 = 24 * LAYER_KV_BYTES           # 12,570,624 B (24 layers); host aligns to 4096 -> 12,574,720 B
K_POOL_HDR_BYTES = 8192                        # [0..272) page_ctrl, [4096..8192) hist_mask FP32[1024]

# Private TEMP allocations inside freed K/V regions of existing 25.8 MB tmp_buf_size!
# Verified ZERO collisions with any of the 776 nodes in decode.om:
TEMP_VFLAT  = 0x200000  # 4,096 B: hoisted v_proj output
TEMP_VRESH  = 0x202000  # 4,096 B: hoisted v_reshape output
TEMP_VCUR   = 0x204000  #   512 B: hoisted v_cur (protected across all pages!)
TEMP_OP     = 0x210000  # 4,096 B: [16, 128] S16 pv output / reshape_ctx input
TEMP_OACC   = 0x212000  # 4,096 B: [16, 128] S16 running Online-Softmax accumulator
TEMP_HMASK  = 0x214000  # 2,048 B: [1024] S16 history-page mask
TEMP_KSLOT  = 0x300000  # 523,776 B: per-layer K page staging slot (1 layer)
TEMP_VSLOT  = 0xE00000  # 523,776 B: per-layer V page staging slot (1 layer)
TEMP_TMASK  = 37888     # 2,048 B: [1024] S16 tail-page mask (from N012 attention_mask)

# Private XRAM scratch (verified unused: max ATC ldxr in decode.om ends at 0xD80)
XR_CTRL     = 0x1000    # [0x1000..0x1110): active_pages, page_stride_24, page_table[0..63]
XR_P        = 0x1120    # current page index p
XR_K_LO     = 0x1124    # k_pool physical base lo32 (TaskInfo 0x138)
XR_K_HI     = 0x1128    # k_pool physical base hi32 (TaskInfo 0x13C)
XR_V_LO     = 0x112C    # v_pool physical base lo32 (TaskInfo 0x140)
XR_V_HI     = 0x1130    # v_pool physical base hi32 (TaskInfo 0x144)
XR_K_OFF    = 0x1134    # 8192 + pid * page_stride_24 + L * 523776
XR_V_OFF    = 0x1138    # pid * page_stride_24 + L * 523776
XR_LAST_P   = 0x113C    # active_pages - 1
XR_MP       = 0x1140    # [0x1140..0x1180): m_p[0..15]   (biased u32 Q8)
XR_LP       = 0x1180    # [0x1180..0x11C0): l_p[0..15]   (u32 Q8)
XR_MACC     = 0x11C0    # [0x11C0..0x1200): m_acc[0..15] (biased u32 Q8)
XR_LACC     = 0x1200    # [0x1200..0x1240): l_acc[0..15] (u32 Q8)

# Donor GLP offsets in decode.om param_head
PH_DEC_KCACHE_GLP = 0x28D79330  # 240 B (N018 k_cache_all)
PH_DEC_VCACHE_GLP = 0x28D79FA0  # 240 B (N024 v_cache_all)
PH_DEC_VEXP_A     = 685608704   # 160 B (softmax vexp LUT part 1 -> xr 0x4D0, pipe8 glp[35])
PH_DEC_VEXP_B     = 685608864   # 144 B (softmax vexp LUT part 2 -> xr 0xC00, pipe8 glp[55])


def _make_1layer_kv_glp(orig_ph: bytes, src_off: int) -> bytes:
    """Clone decode.om's 240-byte k_cache_all/v_cache_all GLP and set R = 2046 rows (1 layer = 523,776 B)."""
    blob = bytearray(orig_ph[src_off : src_off + 240])
    assert len(blob) == 240
    # R = 2 * 1023 = 2046 = 0x07FE, R * 128 = 261,888 = 0x03FF00
    glp0_lo, glp0_hi = 0xFE000080, 0x00000107
    glp1_lo, glp1_hi = 0x0103FF00, 0x00000100
    # dld glp[0], glp[1] at +0x000, +0x008
    struct.pack_into("<2I", blob, 0x000, glp0_lo, glp0_hi)
    struct.pack_into("<2I", blob, 0x008, glp1_lo, glp1_hi)
    # ubt glp[0], glp[1] at +0x070, +0x078
    struct.pack_into("<2I", blob, 0x070, glp1_lo, glp1_hi)
    struct.pack_into("<2I", blob, 0x078, glp1_lo, glp1_hi)
    # dst glp[0] at +0x0C8 (dst glp[2] at +0x0D8 already has H=1023: 0xF0001008, 0x3F!)
    struct.pack_into("<2I", blob, 0x0C8, glp0_lo, glp0_hi)
    return bytes(blob)


def _build_n12_dual_mask(n12_words: Sequence[int], new_start: int) -> List[int]:
    """Extend N012 attention_mask to preprocess BOTH tail_mask (->37888) and hist_mask (->TEMP_HMASK).

    Also caches k_pool & v_pool physical bases in XRAM and loads page_ctrl (272 B) once!
    Runs inside N012's single actva/allocbg(1) epoch -> ZERO extra UB bank groups!
    """
    assert len(n12_words) == 90
    assert n12_words[7] == P.w_mov_imm(3, TEMP_TMASK)
    assert n12_words[71] == P.w_dstr(P.BASE_TEMP, 3, src_udt=1)
    assert (n12_words[72] & 0x7F) == 0x30  # frvbg.ubt bg[0]

    ins_pos = 72
    a = P.AsmBuilder(new_start + ins_pos)
    # Drain first transfer (tail_mask -> 37888) before reusing UB bg[0]
    for pipe in (P.PIPE_DLD, P.PIPE_UBT, P.PIPE_DST):
        a.emit(P.w_enew(7))
        a.emit(P.w_eset(pipe, 7))
        a.emit(P.w_ewait(P.PIPE_S, 7))

    # Save k_pool (0x138/0x13C) & v_pool (0x140/0x144) physical bases to XRAM
    a.emit(P.w_mov_raml2reg(4, 0x138))
    a.emit(P.w_mov_reg2raml(XR_K_LO, 4))
    a.emit(P.w_mov_reg2spr(15, 4))
    a.emit(P.w_mov_raml2reg(4, 0x13C))
    a.emit(P.w_mov_reg2raml(XR_K_HI, 4))
    a.emit(P.w_mov_reg2spr(19, 4))
    a.emit(P.w_mov_raml2reg(4, 0x140))
    a.emit(P.w_mov_reg2raml(XR_V_LO, 4))
    a.emit(P.w_mov_raml2reg(4, 0x144))
    a.emit(P.w_mov_reg2raml(XR_V_HI, 4))

    # Load page_ctrl (272 B = 16B-aligned >= 8 + 64*4) from k_pool+0 -> XRAM[0x1000]
    a.emit(P.w_mov_imm(20, XR_CTRL))
    a.emit(P.w_mov_imm(21, 0))
    a.emit(P.w_mov_imm(22, 272))
    a.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
    a.emit(P.w_enew(7))
    a.emit(P.w_eset(P.PIPE_XR, 7))
    a.emit(P.w_ewait(P.PIPE_S, 7))

    # Precompute last_p = active_pages - 1
    a.emit(P.w_mov_raml2reg(20, XR_CTRL))
    a.emit(P.w_subi(20, 20, 1, P.TY_U32))
    a.emit(P.w_mov_reg2raml(XR_LAST_P, 20))

    # Point spr15/19 = k_pool + 4096 (hist_mask FP32[1024]), dst X3 = TEMP_HMASK
    a.emit(P.w_mov_imm(5, 4096))
    a.emit_add64_spr15_19(XR_K_LO, XR_K_HI, x_off=5, x_lo=4, x_hi=6, x_base=7, tag="hmask24")
    a.emit(P.w_mov_imm(3, TEMP_HMASK))
    a.emit(P.w_mov_imm(1, 0))
    a.emit(P.w_mov_imm(4, 0))
    a.emit(P.w_mov_imm(5, 0x80000000))
    a.emit(P.w_mov_imm(6, 0))
    # Reuse exact dld -> dtrans -> dstr words from N012 [rel 63..71]
    a.extend(n12_words[63:72])
    return list(n12_words[:ins_pos]) + a.finish() + list(n12_words[ins_pos:])


def _build_1layer_kv_load_node(
    new_start: int,
    glp_ph_off: int,
    pitch_ti_addr: int,
    base_lo_xr: int,
    base_hi_xr: int,
    off_xr: int,
    dst_temp: int,
    tag: str,
) -> List[int]:
    """Emit a self-contained 1-layer (2ch x 1023 x 128 FP16 = 523,776 B) Preprocess node.

    Uses allocbg(4) + frvbg.ubt bg[0..3] (fits 523,776 B inside single 1 MB UB window!).
    """
    a = P.AsmBuilder(new_start)
    a.emit(P.w_fset(P.PIPE_S, 30, 1))
    a.emit(P.w_fset(P.PIPE_S, 30, 0))
    a.emit(P.w_mov_raml2reg(0, pitch_ti_addr))  # X0 = input pitch (256 B)
    a.emit(P.w_mov_imm(1, 0))
    a.emit(P.w_mov_imm(2, 0))
    a.emit(P.w_actva(0))
    a.emit(P.w_allocbg(4))
    a.emit(P.w_mov_imm(3, dst_temp))
    a.emit(P.w_mov_imm(4, 0x5A0))
    a.emit(P.w_mov_imm(5, glp_ph_off))
    a.emit(P.w_mov_imm(6, 240))
    a.emit(P.w_ldxr(P.BASE_INST, 4, 5, 6))
    for pipe in (P.PIPE_DLD, P.PIPE_UBT, P.PIPE_DST):
        a.emit(P.w_enew(7))
        a.emit(P.w_eset(P.PIPE_XR, 7))
        a.emit(P.w_ewait(pipe, 7))
    a.emit(P.w_mov_imm(6, 112))
    a.emit(P.w_ldgp(P.PIPE_DLD, 0, 6, 0x5A0))
    a.emit(P.w_mov_imm(6, 88))
    a.emit(P.w_ldgp(P.PIPE_UBT, 0, 6, 0x610))
    a.emit(P.w_mov_imm(6, 40))
    a.emit(P.w_ldgp(P.PIPE_DST, 0, 6, 0x668))
    for pipe in (P.PIPE_DLD, P.PIPE_UBT, P.PIPE_DST):
        a.emit(P.w_enew(7))
        a.emit(P.w_eset(pipe, 7))
        a.emit(P.w_ewait(P.PIPE_XR, 7))

    # Set dld glp[6] stride for H=1023 (exact copy of N018 [2475..2488])
    a.emit(P.w_mov_reg(4, 0))
    a.emit(P.w_shri(4, 4, 4, P.TY_U32))
    a.emit(P.w_mov_imm(5, 10))
    a.emit(P.w_mov_imm(6, 0))
    a.emit(P.w_muli(7, 4, 1023, P.TY_U32))
    a.emit(P.w_mov_reg(8, 7))
    a.emit(P.w_shli(7, 8, 24))
    a.emit(P.w_parity(0x14 | (0 << 7) | (5 << 11) | (5 << 17) | (7 << 23)))   # or X5, X5, X7
    a.emit(P.w_shri(8, 8, 8, P.TY_U32))
    a.emit(P.w_parity(0x14 | (0 << 7) | (6 << 11) | (6 << 17) | (8 << 23)))   # or X6, X6, X8
    a.emit(P.w_shli(4, 4, 8))
    a.emit(P.w_parity(0x14 | (0 << 7) | (5 << 11) | (5 << 17) | (4 << 23)))   # or X5, X5, X4
    a.emit(P.w_sglp(P.PIPE_DLD, 6, 5, 6))

    # 64-bit carry-safe spr15/19 = pool_base + off_xr
    a.emit(P.w_mov_raml2reg(5, off_xr))
    a.emit_add64_spr15_19(base_lo_xr, base_hi_xr, x_off=5, x_lo=4, x_hi=6, x_base=7, tag=tag)

    # Single-shot dld.inout_base (X1=0) -> dtrans -> dstr.temp_base (X3=dst_temp)
    a.emit(P.w_mov_imm(1, 0))
    a.emit(P.w_mov_imm(4, 0))
    a.emit(P.w_mov_imm(5, 0x80000000))
    a.emit(P.w_mov_imm(6, 0))
    a.emit(P.w_enew(7))
    a.emit(P.w_eset(P.PIPE_UBT, 7))
    a.emit(P.w_ewait(P.PIPE_DLD, 7))
    a.emit(P.w_dld(P.BASE_INOUT, 6, 1, 4, swid=0))
    a.emit(P.w_enew(7))
    a.emit(P.w_eset(P.PIPE_DLD, 7))
    a.emit(P.w_ewait(P.PIPE_UBT, 7))
    a.emit(P.w_parity(0x50 | (5 << 11) | (6 << 17)))  # dtrans Xd=X5 Xn=X6
    a.emit(P.w_dstr(P.BASE_TEMP, 3, src_udt=1))

    # Free all 4 bank groups & full e[0] drain
    for bg in range(4):
        a.emit(P.w_frvbg(P.PIPE_UBT, bg))
    for pipe in (P.PIPE_XR, P.PIPE_DLD, P.PIPE_DST, P.PIPE_UBT, P.PIPE_UBM):
        a.emit(P.w_enew(0))
        a.emit(P.w_eset(pipe, 0))
        a.emit(P.w_ewait(P.PIPE_S, 0))
    a.emit(P.w_fset(P.PIPE_DST, 31, 1))
    a.emit(P.w_fset(P.PIPE_DST, 31, 0))
    return a.finish()


def _build_paged_mask_add_24(ma_words: Sequence[int], new_start: int) -> List[int]:
    for w in ma_words:
        assert (w & 0x7F) not in P.BRANCH_OPS
    assert ma_words[6] == P.w_mov_imm(2, TEMP_TMASK)
    a = P.AsmBuilder(new_start + 6)
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(21, XR_LAST_P))
    a.emit(P.w_mov_imm(2, TEMP_TMASK))
    a.emit(P.w_cmp(20, 21, P.CMP_EQ, P.TY_U32))
    a.jc("use_tmask")
    a.emit(P.w_mov_imm(2, TEMP_HMASK))
    a.label("use_tmask")
    return list(ma_words[:6]) + a.finish() + list(ma_words[7:])


def _build_instrumented_softmax_24(sm_words: Sequence[int], new_start: int) -> List[int]:
    """Instrument 112-word decode.om softmax (allocbg stays count=1 so layer loop total == 32 == 0 mod 8!)."""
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
        P.w_addi(21, 20, XR_MP, P.TY_U32),   # X21 = &m_p[h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = m_p[h] in s32 Q8
        P.w_addi(22, 22, 65536, P.TY_U32),   # bias +256.0 -> positive u32!
        P.w_mov_reg2ram(21, 22),
    ]
    cap_l = [
        P.w_addi(21, 20, XR_LP, P.TY_U32),   # X21 = &l_p[h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = l_p[h] in u32 Q8 (256..262144)
        P.w_mov_reg2ram(21, 22),
    ]

    part_a = list(sm_words[:65])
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


def _build_merge_node_24(new_start: int, merge_glp_ph_off: int) -> List[int]:
    """Silicon-proven Online-Softmax Merge node (allocbg count=4, Q8 l + Q12 r/w RNE)."""
    a = P.AsmBuilder(new_start)
    a.emit(P.w_fset(P.PIPE_S, 30, 1))
    a.emit(P.w_fset(P.PIPE_S, 30, 0))
    a.emit(P.w_actva(0))
    a.emit(P.w_allocbg(4))

    # 1) Load decode.om's vexp LUT into pipe8 glp[35..69]
    a.emit(P.w_mov_imm(2, 160))
    a.emit(P.w_mov_imm(3, 0x4D0))
    a.emit(P.w_mov_imm(4, PH_DEC_VEXP_A))
    a.emit(P.w_ldxr(P.BASE_INST, 3, 4, 2))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_XR, 2))
    a.emit(P.w_ewait(P.PIPE_V, 2))
    a.emit(P.w_mov_imm(3, 160))
    a.emit(P.w_ldgp(P.PIPE_V, 35, 3, 0x4D0))

    a.emit(P.w_mov_imm(3, 144))
    a.emit(P.w_mov_imm(4, 0xC00))
    a.emit(P.w_mov_imm(5, PH_DEC_VEXP_B))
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

    # Fast-path for active_pages == 1: skip dstr -> TEMP_OP stays BIT-EXACT to shipping decode.om!
    a.emit(P.w_mov_raml2reg(20, XR_CTRL))
    a.emit(P.w_cmpi(20, 1, P.CMP_EQ, P.TY_U32))
    a.jc("merge_epilogue")

    # 3) Load bank 0 (O_acc if p > 0 else O_p) & bank 1 (O_p)
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_imm(9, TEMP_OACC))
    a.emit(P.w_cmpi(20, 0, P.CMP_NE, P.TY_U32))
    a.jc("src0_ready")
    a.emit(P.w_mov_imm(9, TEMP_OP))
    a.label("src0_ready")
    a.emit(P.w_mov_imm(10, TEMP_OP))

    a.emit(P.w_mov_imm(12, 0))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_dld(P.BASE_TEMP, 12, 9, 13, swid=0))
    a.emit(P.w_mov_imm(12, FP16_INV256))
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
    a.emit(P.w_addi(22, 20, XR_MP, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 22))
    a.emit(P.w_addi(22, 20, XR_MACC, P.TY_U32))
    a.emit(P.w_mov_reg2ram(22, 23))
    a.emit(P.w_addi(22, 20, XR_LP, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 22))
    a.emit(P.w_addi(22, 20, XR_LACC, P.TY_U32))
    a.emit(P.w_mov_reg2ram(22, 23))
    a.emit(P.w_vsemad_f16(21, 21, 15, 16, 15))
    a.emit(P.w_bar())
    a.emit(P.w_addi(20, 20, 4, P.TY_U32))
    a.emit(P.w_addi(21, 21, 256, P.TY_U32))
    a.emit(P.w_cmpi(20, 64, P.CMP_LT, P.TY_U32))
    a.jc("init_loop")
    a.jmp("merge_store")

    # p > 0: 16-head Online-Softmax Merge (Q8 l + Q12 r/w RNE + zero-overflow guard, all GPRs <= X28)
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
    a.emit(P.w_addi(27, 20, XR_MACC, P.TY_U32))
    a.emit(P.w_mov_rram2reg(23, 27))
    a.emit(P.w_addi(27, 20, XR_MP, P.TY_U32))
    a.emit(P.w_mov_rram2reg(24, 27))
    a.emit(P.w_addi(27, 20, XR_LACC, P.TY_U32))
    a.emit(P.w_mov_rram2reg(25, 27))
    a.emit(P.w_addi(27, 20, XR_LP, P.TY_U32))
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
    a.emit(P.w_addi(23, 20, XR_MACC, P.TY_U32))
    a.emit(P.w_mov_reg2ram(23, 27))
    a.emit(P.w_addi(23, 20, XR_LACC, P.TY_U32))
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

    # 5) Store merged [16, 128] S16 -> TEMP_OP (final page) or TEMP_OACC (intermediate page)
    a.label("merge_store")
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(21, XR_LAST_P))
    a.emit(P.w_mov_imm(11, TEMP_OP))
    a.emit(P.w_cmp(20, 21, P.CMP_EQ, P.TY_U32))
    a.jc("dst_ready")
    a.emit(P.w_mov_imm(11, TEMP_OACC))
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

    a.label("merge_epilogue")
    for bg in range(4):
        a.emit(P.w_frvbg(P.PIPE_V, bg))
    for pipe in (P.PIPE_XR, P.PIPE_DLD, P.PIPE_DST, P.PIPE_UBM, P.PIPE_V):
        a.emit(P.w_enew(0))
        a.emit(P.w_eset(pipe, 0))
        a.emit(P.w_ewait(P.PIPE_S, 0))
    a.emit(P.w_fset(P.PIPE_DST, 31, 1))
    a.emit(P.w_fset(P.PIPE_DST, 31, 0))
    return a.finish()


def compile_n24_paged16k(
    donor_om: Path | str = DONOR_N24_OM,
    output_om: Path | str | None = None,
) -> Path:
    """Compile full 24-layer decode.om into 16K-32K+ Paged Online-Softmax decode_paged16k.om."""
    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    assert len(W) == 122624, f"Unexpected decode.om word count: {len(W)}"

    # Load verified 432 B Merge GLP template from layer0_ctx256 donor
    _, ph_n1, _, _, _ = P.writer.decompose(str(DONOR_N1_OM))
    merge_glp_blob = _make_merge_glp(ph_n1)
    k1l_glp_blob = _make_1layer_kv_glp(ph, PH_DEC_KCACHE_GLP)
    v1l_glp_blob = _make_1layer_kv_glp(ph, PH_DEC_VCACHE_GLP)

    assert len(ph) % 16 == 0
    merge_glp_off = len(ph)
    k1l_glp_off = merge_glp_off + len(merge_glp_blob)
    v1l_glp_off = k1l_glp_off + len(k1l_glp_blob)
    new_ph = ph + merge_glp_blob + k1l_glp_blob + v1l_glp_blob
    assert len(new_ph) % 16 == 0

    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    vmax_sites = [i for i, w in enumerate(W) if (w & 0x7F) == 0x3A]
    assert len(vmax_sites) == 24

    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))

    # Map all 24 layers' attention regions
    layers = []
    for L in range(24):
        sm = max(idx for idx, s in enumerate(starts) if s < vmax_sites[L])
        ka, qk, sc, ma = sm - 4, sm - 3, sm - 2, sm - 1
        va = next(k for k in range(sm + 1, sm + 10) if (nrange(k)[1] - nrange(k)[0]) == 118)
        pv, rc = va + 1, va + 2
        layers.append((L, ka, qk, sc, ma, sm, va, pv, rc))

    # Build new instruction stream node-by-node with global target map for prologue <-> epilogue jumps!
    out: List[int] = []
    gmap: Dict[int, int] = {}

    def emit_raw_slice(old_s: int, old_e: int, defer_global: bool = False):
        new_s = len(out)
        for k in range(old_s, old_e):
            gmap[k] = new_s + (k - old_s)
        if defer_global:
            out.extend(W[old_s:old_e])
        else:
            out.extend(P.relocate_slice(W[old_s:old_e], old_s, new_s, global_target_map=gmap))

    # 1) Prologue + N00..N11 [0 .. starts[12]) — defer global branch relocation until epilogue mapped
    s12, e12 = nrange(12)
    emit_raw_slice(0, s12, defer_global=True)

    # 2) N012 extended dual mask (tail_mask -> 37888, hist_mask -> TEMP_HMASK, load page_ctrl!)
    out.extend(_build_n12_dual_mask(W[s12:e12], len(out)))

    # 3) Walk remaining nodes N13..end, transforming each layer L00..L23 cleanly!
    cur_node = 13
    for (L, ka, qk, sc, ma, sm, va, pv, rc) in layers:
        # Emit all nodes before layer L's attention block, SKIPPING removed upfront N018 k_cache_all!
        while cur_node < ka:
            if cur_node == 18:
                cur_node += 1
                continue
            s, e = nrange(cur_node)
            emit_raw_slice(s, e)
            cur_node += 1

        # For L >= 1: hoist MID[sm+1 .. va) right BEFORE the page loop, relocating v_flat/v_resh/v_cur!
        if L >= 1:
            mids = list(range(sm + 1, va))
            vp = next(k for k in mids if (nrange(k)[1] - nrange(k)[0]) == 177)
            vr, vq = vp + 1, vp + 2
            vs = (vq + 1) if L != 19 else -1
            for mk in mids:
                ms, me = nrange(mk)
                mw = list(W[ms:me])
                if mk == vp:
                    mw[31] = P.w_mov_imm(3, TEMP_VFLAT)
                elif mk == vr:
                    mw[4] = P.w_mov_imm(0, TEMP_VFLAT)
                    if L != 19:
                        mw[5] = P.w_mov_imm(1, TEMP_VRESH)
                elif mk == vq:
                    if L != 19:
                        mw[3] = P.w_mov_imm(1, TEMP_VRESH)
                    mw[4] = P.w_mov_imm(2, TEMP_VCUR)
                elif mk == vs:
                    mw[11] = P.w_mov_imm(7, TEMP_VRESH)
                out.extend(P.relocate_slice(mw, ms, len(out)))

        # Layer L page loop init: p = 0
        lp_init = P.AsmBuilder(len(out))
        lp_init.emit(P.w_mov_imm(20, 0))
        lp_init.emit(P.w_mov_reg2raml(XR_P, 20))
        out.extend(lp_init.finish())

        # Layer L page loop header:
        #   pid = page_table[p]
        #   v_off = pid * page_stride_24 + L * LAYER_KV_BYTES
        #   k_off = v_off + 8192
        loop_head = len(out)
        lh = P.AsmBuilder(loop_head)
        lh.emit(P.w_mov_raml2reg(20, XR_P))
        lh.emit(P.w_muli(21, 20, 4, P.TY_U32))
        lh.emit(P.w_addi(21, 21, XR_CTRL + 8, P.TY_U32))
        lh.emit(P.w_mov_rram2reg(22, 21))                     # X22 = pid
        lh.emit(P.w_mov_raml2reg(23, XR_CTRL + 4))            # X23 = page_stride_24
        lh.emit(P.w_mul(24, 22, 23, P.TY_U32))                # X24 = pid * page_stride_24
        if L > 0:
            lh.emit(P.w_addi(24, 24, L * LAYER_KV_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(XR_V_OFF, 24))
        lh.emit(P.w_addi(25, 24, K_POOL_HDR_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(XR_K_OFF, 25))
        out.extend(lh.finish())

        # --- LOOP BODY (total allocbg == 4+4+2+4+1+4+1+2+6+4 == 32 == 0 mod 8!) ---
        # 1) k_load_1L (allocbg=4): k_pool + k_off -> TEMP_KSLOT
        out.extend(
            _build_1layer_kv_load_node(
                len(out), k1l_glp_off, 0x16C, XR_K_LO, XR_K_HI, XR_K_OFF, TEMP_KSLOT, f"kL{L}"
            )
        )
        # 2) v_load_1L (allocbg=4): v_pool + v_off -> TEMP_VSLOT
        out.extend(
            _build_1layer_kv_load_node(
                len(out), v1l_glp_off, 0x170, XR_V_LO, XR_V_HI, XR_V_OFF, TEMP_VSLOT, f"vL{L}"
            )
        )
        # 3) k_append (allocbg=2): repoint k_cache slice X1 -> TEMP_KSLOT
        kas, kae = nrange(ka)
        kaw = list(W[kas:kae])
        kaw[5] = P.w_mov_imm(1, TEMP_KSLOT)
        out.extend(P.relocate_slice(kaw, kas, len(out)))

        # 4) qk (allocbg=4) + 5) scale (allocbg=1)
        qks, qke = nrange(qk)
        out.extend(P.relocate_slice(W[qks:qke], qks, len(out)))
        scs, sce = nrange(sc)
        out.extend(P.relocate_slice(W[scs:sce], scs, len(out)))

        # 6) mask_add (allocbg=4): dynamic tail_mask vs hist_mask
        mas, mae = nrange(ma)
        out.extend(_build_paged_mask_add_24(W[mas:mae], len(out)))

        # 7) softmax (allocbg=1): instrumented m_p/l_p capture
        sms, sme = nrange(sm)
        out.extend(_build_instrumented_softmax_24(W[sms:sme], len(out)))

        # 8) v_append (allocbg=2): repoint v_cache slice X1 -> TEMP_VSLOT (and for L>=1 v_cur -> TEMP_VCUR)
        vas, vae = nrange(va)
        vaw = list(W[vas:vae])
        vaw[5] = P.w_mov_imm(1, TEMP_VSLOT)
        if L >= 1:
            vaw[52] = P.w_mov_imm(1, TEMP_VCUR)
        out.extend(P.relocate_slice(vaw, vas, len(out)))

        # 9) pv (allocbg=6): repoint output X2/X3 -> TEMP_OP (protects q_rope!)
        pvs, pve = nrange(pv)
        pvw = list(W[pvs:pve])
        pvw[35] = P.w_mov_imm(2, TEMP_OP)
        pvw[36] = P.w_mov_imm(3, TEMP_OP)
        out.extend(P.relocate_slice(pvw, pvs, len(out)))

        # 10) Online-Softmax Merge (allocbg=4): Q8/Q12 RNE native merge (active==1 fast-path skips dstr!)
        out.extend(_build_merge_node_24(len(out), merge_glp_off))

        # Layer L page loop tail: p += 1; if p < active_pages: jc loop_head
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, XR_P))
        lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
        lt.emit(P.w_mov_reg2raml(XR_P, 20))
        lt.emit(P.w_mov_raml2reg(21, XR_CTRL))
        lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32))
        lt.emit(P.w_jc(loop_head * P.WORD))
        out.extend(lt.finish())

        # Emit reshape_ctx (rc) reading from TEMP_OP!
        rcs, rce = nrange(rc)
        rcw = list(W[rcs:rce])
        rcw[4] = P.w_mov_imm(0, TEMP_OP)
        out.extend(P.relocate_slice(rcw, rcs, len(out)))

        cur_node = rc + 1

    # 4) Remaining nodes after L23 reshape_ctx through epilogue (including batch loop back-edges!)
    tail_s, _ = nrange(cur_node)
    emit_raw_slice(tail_s, len(W))

    # Re-relocate deferred prologue slice [0..s12) now that epilogue is in gmap!
    out[0:s12] = P.relocate_slice(W[0:s12], 0, 0, global_target_map=gmap)

    if len(out) % 2 != 0:
        out.append(P.w_nop())

    # Pack OM with UNCHANGED tmp_buf_size (25,837,568 B = 25.8 MB constant for 1K..32K+!)
    om = P.pack_om(
        new_ph,
        out,
        item,
        info.tmp_buf_size,
        orig_tmp_buf_size=info.tmp_buf_size,
        crc=info.crc or 0,
        rsv2=info.rsv2 or 0,
    )
    dest = Path(output_om) if output_om is not None else Path(
        Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged")) / "decode_paged16k.om"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(
        f"Compiled {dest}: {len(W)}w -> {len(out)}w (+{len(out)-len(W)}w), "
        f"size={len(om):,} B, tmp_buf_size={info.tmp_buf_size:,} B (UNCHANGED 25.8 MB!)"
    )
    return dest


if __name__ == "__main__":
    compile_n24_paged16k()
