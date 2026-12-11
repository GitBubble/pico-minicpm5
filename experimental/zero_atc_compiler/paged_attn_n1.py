#!/usr/bin/env python3
"""Tier-1 Paged Online-Softmax Attention Compiler for MiniCPM5 Layer 0 (N1, Page=256 -> 16K+).

Transforms `layer0_ctx256/inst.om` into `layer0_ctx256_paged16k.om`:
  - Constant TEMP workspace: 393,216 B (384 KiB) for 256..16,384+ tokens!
  - Zero Item-descriptor shape hacks: host allocates contiguous k_pool & v_pool MMZ
    buffers and rebinds input 1 (k_cache) & input 2 (v_cache) via svp_acl_update_data_buffer.
  - k_pool header layout (first 4096 B):
      [0..272)    : page_ctrl = u32 active_pages, u32 page_stride, u32 page_table[0..63]
      [2048..3072): hist_mask = FP32[256] (255 zeros + slot 255 = -64.0)
      [4096 + pid*page_stride): physical page `pid` K cache ([1,2,255,128] FP16 = 130,560 B)
  - v_pool layout:
      [pid*page_stride): physical page `pid` V cache ([1,2,255,128] FP16 = 130,560 B)
  - Exact Normalized Split-KV Online-Softmax Merge executed 100% natively on DPICO V100/V101
    vector + scalar engines (zero CPU round-trips).
  - Enforces DPICO silicon hardware invariants:
      * 16-byte instruction alignment (even word count)
      * Branch bit63 polarity (jc/jnc=1, jmp=0)
      * 64-bit carry-safe spr15/spr19 addressing across 4 GiB MMZ boundary
      * Loop-body allocbg bank-group ring invariance: sum(allocbg) == 24 == 0 (mod 8)
      * active_pages == 1 fast-path: skips merge for bit-exact match to donor OM
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

try:
    from . import pico_isa as P
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]

DONOR_N1_OM = Path(os.environ.get("PICO_DONOR_N1_OM", "work/donors/layer0_ctx256.om"))

# Private TEMP allocations (tmp_buf_size bumped 0x59C00 -> 0x60000 = 393,216 B)
NEW_TMP_SZ  = 0x60000
TEMP_OACC   = 0x5A000  # 4,096 B: [16, 128] S16 running attention output
TEMP_HMASK  = 0x5B000  #   512 B: [256] S16 history-page mask (slot 255 = -64.0)
TEMP_VCUR   = 0x5B400  #   512 B: [2, 1, 128] S16 protected v_cur
TEMP_KCUR   = 0x5B600  #   512 B: [2, 1, 128] S16 protected k_cur
TEMP_MASKED = 0x5C000  # 8,192 B: [16, 256] S16 mask_add output (protects q_rope@34048!)
TEMP_OP     = 24576    # 4,096 B: [16, 128] S16 pv output / reshape_ctx input
TEMP_TMASK  = 28672    #   512 B: [256] S16 tail-page mask (from input attention_mask)

# Private XRAM scratch (verified unused: max ATC ldxr ends at 0xD80)
XR_CTRL     = 0x1000   # [0x1000..0x1110): active_pages, page_stride, page_table[0..63]
XR_P        = 0x1120   # loop page counter p
XR_K_LO     = 0x1124   # k_pool physical base lo32
XR_K_HI     = 0x1128   # k_pool physical base hi32
XR_V_LO     = 0x112C   # v_pool physical base lo32
XR_V_HI     = 0x1130   # v_pool physical base hi32
XR_K_OFF    = 0x1134   # 4096 + pid * page_stride
XR_V_OFF    = 0x1138   # pid * page_stride
XR_LAST_P   = 0x113C   # active_pages - 1
XR_MP       = 0x1140   # [0x1140..0x1180): m_p[0..15]   (s32 Q8)
XR_LP       = 0x1180   # [0x1180..0x11C0): l_p[0..15]   (u32 Q6)
XR_MACC     = 0x11C0   # [0x11C0..0x1200): m_acc[0..15] (s32 Q8)
XR_LACC     = 0x1200   # [0x1200..0x1240): l_acc[0..15] (u32 Q6)

# Donor GLP offsets in layer0_ctx256/inst.om param_head
PH_QROPE_GLP = 0x1B3D300   # 432 B: Eltwise [16, 128] S16 <-> FP16 (UB flat 2048)
PH_VEXP_A    = 0x1B3FEC0   # 160 B: softmax vexp LUT part 1 -> xr 0x4D0, pipe8 glp[35]
PH_VEXP_B    = 0x1B3FF60   # 144 B: softmax vexp LUT part 2 -> xr 0xC00, pipe8 glp[55]

# Exact FP16 power-of-2 S16 scaling pair:
#   dld.glp[8] = 0x00001C00 (scale = 2^-8 = 1/256, zp = 0.0)
#   v.glp[10]  = 0x00005C00 (scale = 2^+8 = 256.0, zp = 0.0)
FP16_INV256 = 0x1C00
FP16_256    = 0x5C00


def _make_merge_glp(orig_ph: bytes) -> bytes:
    """Clone q_rope's 432-byte GLP blob and set S16<->FP16 scales to (2^-8, 2^+8) with zp=0."""
    blob = bytearray(orig_ph[PH_QROPE_GLP : PH_QROPE_GLP + 432])
    assert len(blob) == 432
    # dld.glp[8] at +0x040: input 0 dequant (scale=1/256, zp=0)
    struct.pack_into("<I", blob, 0x040, FP16_INV256)
    # Verify v.glp input0/input1 scales (+0x0B8, +0x0D0) are 1.0 (0x3C00) and zp=0
    assert struct.unpack_from("<2I", blob, 0x0B8) == (0x3C00, 0x3C00)
    assert struct.unpack_from("<2I", blob, 0x0D0) == (0x3C00, 0x3C00)
    # v.glp[10] at +0x0E8: vvasltc output requant scale = 256.0 (0x5C00), zp at +0x0F0 = 0
    struct.pack_into("<2I", blob, 0x0E8, FP16_256, FP16_256)
    struct.pack_into("<2I", blob, 0x0F0, 0, 0)
    return bytes(blob)


def _patch_spr15_19(
    node_words: Sequence[int],
    replace_rel_idx: int,
    base_lo_xr: int,
    base_hi_xr: int,
    off_xr: int,
    new_start: int,
    tag: str,
) -> List[int]:
    for w in node_words:
        assert (w & 0x7F) not in P.BRANCH_OPS, f"Unexpected branch in {tag}"
    a = P.AsmBuilder(new_start + replace_rel_idx)
    a.emit(P.w_mov_raml2reg(5, off_xr))
    a.emit_add64_spr15_19(base_lo_xr, base_hi_xr, x_off=5, x_lo=4, x_hi=6, x_base=7, tag=tag)
    return list(node_words[:replace_rel_idx]) + a.finish() + list(node_words[replace_rel_idx + 4 :])


def _build_n21_dual_mask(n21_words: Sequence[int], new_start: int) -> List[int]:
    """Extend N21 attention_mask to preprocess BOTH tail_mask (->28672) and hist_mask (->0x5B000).

    Runs inside N21's SINGLE actva/allocbg(1) epoch -> ZERO extra UB bank groups!
    Also saves k_pool & v_pool physical bases to XRAM beforehand (or reads TaskInfo 0x128/0x12C).
    """
    # Verify key indices inside N21 [2255..2345) (90 words):
    #   rel 50..53 (2305..2308): spr15/19 <- 0x138/0x13C
    #   rel 66..74 (2321..2329): dld -> enew/eset/ewait -> dtrans -> dstr.temp_base Xd64=X3
    #   rel 75     (2330):       frvbg.ubt bg[0]
    assert len(n21_words) == 90
    assert n21_words[7] == P.w_mov_imm(3, TEMP_TMASK)
    assert n21_words[71] == P.w_dstr(P.BASE_TEMP, 3, src_udt=1)
    assert (n21_words[72] & 0x7F) == 0x30  # frvbg.ubt bg[0]

    # After tail_mask dstr (rel 71), drain dst/ubt/dld, reprogram spr15/19 = k_pool + 2048,
    # set X3 = TEMP_HMASK, and run the exact same dld -> dtrans -> dstr sequence!
    ins_pos = 72
    a = P.AsmBuilder(new_start + ins_pos)
    # Drain first transfer before reusing UB bg[0]
    for pipe in (P.PIPE_DLD, P.PIPE_UBT, P.PIPE_DST):
        a.emit(P.w_enew(7))
        a.emit(P.w_eset(pipe, 7))
        a.emit(P.w_ewait(P.PIPE_S, 7))
    # Save k_pool base from TaskInfo 0x128/0x12C -> XR_K_LO/HI, compute k_pool + 2048 -> spr15/19
    a.emit(P.w_mov_raml2reg(4, 0x128))
    a.emit(P.w_mov_reg2raml(XR_K_LO, 4))
    a.emit(P.w_mov_raml2reg(4, 0x12C))
    a.emit(P.w_mov_reg2raml(XR_K_HI, 4))
    a.emit(P.w_mov_imm(5, 2048))
    a.emit_add64_spr15_19(XR_K_LO, XR_K_HI, x_off=5, x_lo=4, x_hi=6, x_base=7, tag="hmask")
    # Set dst TEMP = TEMP_HMASK, src offset X1 = 0, X4 = 0, X5 = 0x80000000, X6 = 0
    a.emit(P.w_mov_imm(3, TEMP_HMASK))
    a.emit(P.w_mov_imm(1, 0))
    a.emit(P.w_mov_imm(4, 0))
    a.emit(P.w_mov_imm(5, 0x80000000))
    a.emit(P.w_mov_imm(6, 0))
    # Reuse exact dld -> dtrans -> dstr words from N21 [rel 63..71]!
    a.extend(n21_words[63:72])
    return list(n21_words[:ins_pos]) + a.finish() + list(n21_words[ins_pos:])


def _build_n33_paged_mask_add(n33_words: Sequence[int], old_start: int, new_start: int) -> List[int]:
    """Patch N33 mask_add to select tail_mask (28672) on p == active_pages - 1, else hist_mask (0x5B000)."""
    # Verify N33 has no internal branches
    for w in n33_words:
        assert (w & 0x7F) not in P.BRANCH_OPS
    # rel 6 (word 3744): mov.imm2reg X2, #28672
    assert n33_words[6] == P.w_mov_imm(2, TEMP_TMASK)
    a = P.AsmBuilder(new_start + 6)
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(21, XR_LAST_P))
    a.emit(P.w_mov_imm(2, TEMP_TMASK))
    a.emit(P.w_cmp(20, 21, P.CMP_EQ, P.TY_U32))
    a.jc("use_tmask")
    a.emit(P.w_mov_imm(2, TEMP_HMASK))
    a.label("use_tmask")
    return list(n33_words[:6]) + a.finish() + list(n33_words[7:])


def _build_n34_instrumented_softmax(n34_words: Sequence[int], old_start: int, new_start: int) -> List[int]:
    """Instrument N34 softmax to:
      1) Bump allocbg count 1 -> 4 (+3 bank groups so total loop body == 24 == 0 mod 8!).
      2) Capture per-head m_p[h] (s32 Q8) -> XRAM[0x1140 + 4*h] right after vmax ewait.s.
      3) Capture per-head l_p[h] (u32 Q6) -> XRAM[0x1180 + 4*h] right after vsum ewait.s.
    """
    # Exact relative offsets in N34 [3862..3974) (112 words):
    #   rel  5 (3867): allocbg count=1
    #   rel 58 (3920): loop head cmpi X5, #0, >
    #   rel 59 (3921): jnc word3955 (rel 93)
    #   rel 64 (3926): ewait.s e[2]  <-- X9[15:0] = FP16 m_p[h]!
    #   rel 75 (3937): ewait.s e[2]  <-- X9[15:0] = FP16 l_p[h]!
    #   rel 92 (3954): jmp word3920 (rel 58)
    #   rel 93 (3955): nop
    #   rel 94 (3956): frvbg.v bg[0]
    assert len(n34_words) == 112
    assert n34_words[5] == P.w_allocbg(1)
    assert (n34_words[59] & 0x7F) == 0x26
    assert n34_words[64] == P.w_ewait(P.PIPE_S, 2)
    assert n34_words[75] == P.w_ewait(P.PIPE_S, 2)
    assert (n34_words[92] & 0x7F) == 0x24
    assert n34_words[94] == P.w_frvbg(P.PIPE_V, 0)

    # Capture snippets (using X20, X21, X22 — unused by softmax!):
    #   m_p[h]: biased positive u32 in Q8 (m_p_q8 + 65536), so ALL comparisons use proven cmp.u32!
    #   l_p[h]: u32 in Q8 (exp=8, 256..65536 per page), giving 4x higher resolution than Q6!
    cap_m = [
        P.w_mov_imm(20, 16),
        P.w_sub(20, 20, 5, P.TY_S32),        # X20 = h = 16 - X5 (0..15)
        P.w_muli(20, 20, 4, P.TY_U32),       # X20 = 4 * h
        P.w_addi(21, 20, XR_MP, P.TY_U32),   # X21 = &m_p[h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = m_p[h] in s32 Q8
        P.w_addi(22, 22, 65536, P.TY_U32),   # bias +256.0 -> strictly positive u32!
        P.w_mov_reg2ram(21, 22),             # XRAM[&m_p[h]] = biased m_p_q8
    ]
    cap_l = [
        P.w_addi(21, 20, XR_LP, P.TY_U32),   # X21 = &l_p[h]
        P.w_cvt_f16_s32(22, 9, exp=8),       # X22 = l_p[h] in u32 Q8 (256..65536)
        P.w_mov_reg2ram(21, 22),             # XRAM[&l_p[h]] = l_p_q8
    ]
    extra_frvbg = [P.w_frvbg(P.PIPE_V, bg) for bg in (1, 2, 3)]

    body = list(n34_words)
    body[5] = P.w_allocbg(4)  # +3 bank groups!

    # Assemble piecewise and patch the 2 internal branches (rel 59 -> nop, rel 92 -> cmpi)
    part_a = body[:65]            # [0..64] incl. vmax ewait.s
    part_b = body[65:76]          # [65..75] incl. vsum ewait.s
    part_c = body[76:95]          # [76..94] incl. jmp, nop, frvbg bg[0]
    part_d = body[95:]            # [95..111]

    out = part_a + cap_m + part_b + cap_l + part_c + extra_frvbg + part_d
    # Recompute exact targets for the 2 internal branches:
    idx_cmpi = 58
    idx_jnc = 59
    idx_nop = 65 + len(cap_m) + len(part_b) + len(cap_l) + (93 - 76)
    idx_jmp = idx_nop - 1
    assert out[idx_nop] == P.w_nop()
    assert (out[idx_jmp] & 0x7F) == 0x24
    out[idx_jnc] = P.w_jnc((new_start + idx_nop) * P.WORD)
    out[idx_jmp] = P.w_jmp((new_start + idx_cmpi) * P.WORD)
    return out


def _build_online_softmax_merge_node(
    new_start: int,
    merge_glp_ph_off: int,
) -> List[int]:
    """Emit the complete native PICO Online-Softmax Merge node (allocbg count=4).

    Inputs:
      - TEMP[TEMP_OP]   (24576, 4096B S16): O_p[16, 128] from N35 pv
      - TEMP[TEMP_OACC] (0x5A000, 4096B S16): O_acc[16, 128] from pages 0..p-1 (for p > 0)
      - XRAM[XR_MP/LP]  : m_p[0..15] (s32 Q8), l_p[0..15] (u32 Q6)
      - XRAM[XR_MACC/LACC]: m_acc[0..15], l_acc[0..15]
    Outputs:
      - Updates XRAM[XR_MACC/LACC]
      - Writes merged O_acc -> TEMP[TEMP_OACC] if p < last_p, else TEMP[TEMP_OP] (24576)!
    Fast path:
      - If active_pages == 1, jumps directly to end (bit-exact donor behavior!).
    """
    a = P.AsmBuilder(new_start)

    # Standard node open (exact mirror of q_rope + softmax vexp LUT).
    # Runs for ALL active_pages >= 1 so total loop allocbg == 24 == 0 (mod 8) always!
    a.emit(P.w_fset(P.PIPE_S, 30, 1))
    a.emit(P.w_fset(P.PIPE_S, 30, 0))
    a.emit(P.w_actva(0))
    a.emit(P.w_allocbg(4))

    # 1) Load softmax vexp LUT into pipe8 glp[35..69] (exact copy of softmax [3868..3885])
    a.emit(P.w_mov_imm(2, 160))
    a.emit(P.w_mov_imm(3, 0x4D0))
    a.emit(P.w_mov_imm(4, PH_VEXP_A))
    a.emit(P.w_ldxr(P.BASE_INST, 3, 4, 2))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_XR, 2))
    a.emit(P.w_ewait(P.PIPE_V, 2))
    a.emit(P.w_mov_imm(3, 160))
    a.emit(P.w_ldgp(P.PIPE_V, 35, 3, 0x4D0))

    a.emit(P.w_mov_imm(3, 144))
    a.emit(P.w_mov_imm(4, 0xC00))
    a.emit(P.w_mov_imm(5, PH_VEXP_B))
    a.emit(P.w_ldxr(P.BASE_INST, 4, 5, 3))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_XR, 2))
    a.emit(P.w_ewait(P.PIPE_V, 2))
    a.emit(P.w_mov_imm(3, 144))
    a.emit(P.w_ldgp(P.PIPE_V, 55, 3, 0xC00))

    # 2) Load 432 B Merge GLP (cloned from q_rope with dld=1/256, v_out=256)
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

    # Fast-path for active_pages == 1: skip dstr so TEMP[24576] stays BIT-EXACT to donor,
    # while still retiring allocbg(4) cleanly so total model allocbg == 128 == 0 (mod 8)!
    a.emit(P.w_mov_raml2reg(20, XR_CTRL))
    a.emit(P.w_cmpi(20, 1, P.CMP_EQ, P.TY_U32))
    a.jc("merge_epilogue")

    # 3) Load bank 0 (O_acc if p > 0, else O_p so bank 0 is guaranteed finite!) & bank 1 (O_p)
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_imm(9, TEMP_OACC))
    a.emit(P.w_cmpi(20, 0, P.CMP_NE, P.TY_U32))
    a.jc("src0_ready")
    a.emit(P.w_mov_imm(9, TEMP_OP))
    a.label("src0_ready")
    a.emit(P.w_mov_imm(10, TEMP_OP))

    # dld bank 0 (0x00000) <- TEMP[X9]
    a.emit(P.w_mov_imm(12, 0))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_dld(P.BASE_TEMP, 12, 9, 13, swid=0))
    # Ensure dld.glp[8] = (1/256, 0) for bank 1 load too
    a.emit(P.w_mov_imm(12, FP16_INV256))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_sglp(P.PIPE_DLD, 8, 12, 13))
    # dld bank 1 (0x80000) <- TEMP[X10]
    a.emit(P.w_mov_imm(12, 0x80000))
    a.emit(P.w_mov_imm(13, 0))
    a.emit(P.w_dld(P.BASE_TEMP, 12, 10, 13, swid=0))
    a.emit(P.w_enew(1))
    a.emit(P.w_eset(P.PIPE_DLD, 1))
    a.emit(P.w_ewait(P.PIPE_V, 1))

    # 4) Branch on p == 0 vs p > 0
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_cmpi(20, 0, P.CMP_NE, P.TY_U32))
    a.jc("merge_p_gt0")

    # --- CASE p == 0: copy m_p -> m_acc, l_p -> l_acc; zero bank 0 (16 x 128 elems) so vvasltc writes 0 + O_p -> O_acc ---
    a.emit(P.w_mov_imm(20, 0))           # h_byte = 0..60
    a.emit(P.w_mov_imm(21, 0))           # UB bank 0 head addr
    a.emit(P.w_mov_imm(15, 0))           # FP16 0.0
    a.emit(P.w_mov_imm(16, 128))         # 128 elems/head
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

    # --- CASE p > 0: 16-head Online-Softmax Merge (strictly using X0..X28, Q8 l + Q12 r/w + RNE!) ---
    # Register map inside head_loop (all <= X28):
    #   X4  = 0 (vmax xm=4 mode reg)
    #   X9  = vmax scalar result (r_fp16)
    #   X11 = 0x80000009 (vmax scalar dst X9)
    #   X15 = 0 (FP16 0.0)
    #   X16 = 128 (elems/head)
    #   X17 = 16 (scalar vexp lane length)
    #   X18 = 0x1000 (UB scratch inside bank 0, right after 4096 B O_acc!)
    #   X19 = 4096 (+16.0 in Q8: positive upper clamp for |m_old - m_cur|!)
    #   X20 = h_byte (0, 4, ..., 60)
    #   X21 = UB bank 0 head addr (h * 256)
    #   X22 = UB bank 1 head addr (0x80000 + h * 256)
    #   X23 = m_old (biased u32 Q8) / tmp, X24 = m_cur (biased u32 Q8) / tmp
    #   X25 = l_old (u32 Q8) / rem, X26 = l_cur (u32 Q8)
    #   X27 = m_new, X28 = abs_d_q8 / d_fp16 / r_q12 / w_old
    #   X5  = flag (0=scale_cur, 1=scale_old) / w_cur
    #   X6  = l_old_s (u32 Q8)
    #   X7  = l_cur_s / l_new (u32 Q8)
    a.label("merge_p_gt0")
    a.emit(P.w_mov_imm(4, 0))
    a.emit(P.w_mov_imm(11, 0x80000009))
    a.emit(P.w_mov_imm(15, 0))
    a.emit(P.w_mov_imm(16, 128))
    a.emit(P.w_mov_imm(17, 16))
    a.emit(P.w_mov_imm(18, 0x1000))      # UB scratch INSIDE bank 0 (proven on silicon!)
    a.emit(P.w_mov_imm(19, 4096))        # +16.0 in Q8 (positive clamp for |m_old - m_cur|!)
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

    # Compare m_old < m_cur using 100% silicon-proven cmp.u32 (both biased positive +65536)!
    a.emit(P.w_cmp(23, 24, P.CMP_LT, P.TY_U32))
    a.jc("cur_gt_old")

    # m_old >= m_cur: m_new = X23, abs_d_q8 = X23 - X24 (>= 0), flag X5 = 0 (scale cur)
    a.emit(P.w_mov_reg(27, 23))
    a.emit(P.w_sub(28, 23, 24, P.TY_S32))
    a.emit(P.w_mov_imm(5, 0))
    a.jmp("have_diff")

    a.label("cur_gt_old")
    # m_cur > m_old: m_new = X24, abs_d_q8 = X24 - X23 (> 0), flag X5 = 1 (scale old)
    a.emit(P.w_mov_reg(27, 24))
    a.emit(P.w_sub(28, 24, 23, P.TY_S32))
    a.emit(P.w_mov_imm(5, 1))

    a.label("have_diff")
    # Clamp positive abs_d_q8 <= 4096 (+16.0) using proven cmp.u32!
    a.emit(P.w_cmp(28, 19, P.CMP_LT, P.TY_U32))
    a.jc("diff_clamped")
    a.emit(P.w_mov_reg(28, 19))
    a.label("diff_clamped")

    # Convert POSITIVE abs_d_q8 -> FP16 (identical to ATC softmax!) then negate with proven neg.f16!
    a.emit(P.w_cvt_s32_f16(28, 28, exp=8))
    a.emit(P.w_neg_f16(28, 28))

    # Hardware r_fp16 = exp(-|m_old - m_cur|) via UB bank 0 scratch 0x1000:
    a.emit(P.w_vsemad_f16(18, 21, 15, 17, 28))
    a.emit(P.w_bar())
    a.emit(P.w_vexp_f16(18, 18, 17, tail_xt=16))
    a.emit(P.w_bar())
    a.emit(P.w_vmax_f16(11, 18, 17, xm_mode=4))
    a.emit(P.w_enew(2))
    a.emit(P.w_eset(P.PIPE_V, 2))
    a.emit(P.w_ewait(P.PIPE_S, 2))

    # r_q12 (X28) = cvt.f16->s32(X9, exp=12) in [0..4096] (4x finer than Q10!)
    a.emit(P.w_cvt_f16_s32(28, 9, exp=12))

    # Rescale l_old or l_cur (u32 Q8) by r_q12 with round-to-nearest AND zero-overflow guard!
    #   If operand >= 0x100000 (4096.0 in Q8), pre-shift right by 4 -> ((op>>4)*r + 128) >> 8
    #   Else: (op * r + 2048) >> 12  (full 20b x 12b precision!)
    a.emit(P.w_mov_imm(23, 0x100000))    # overflow guard threshold (4096.0 in Q8)
    a.emit(P.w_cmpi(5, 0, P.CMP_NE, P.TY_U32))
    a.jc("scale_old")

    # scale_cur: l_old_s = X25, l_cur_s = round(X26 * r_q12 / 4096)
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
    # scale_old: l_old_s = round(X25 * r_q12 / 4096), l_cur_s = X26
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
    # l_new (X7) = l_old_s (X6) + l_cur_s (X7); guard >= 1
    a.emit(P.w_add(7, 6, 7, P.TY_U32))
    a.emit(P.w_cmpi(7, 0, P.CMP_NE, P.TY_U32))
    a.jc("lnew_nz")
    a.emit(P.w_mov_imm(7, 1))
    a.label("lnew_nz")
    # Store updated m_acc[h] = X27, l_acc[h] = X7
    a.emit(P.w_addi(23, 20, XR_MACC, P.TY_U32))
    a.emit(P.w_mov_reg2ram(23, 27))
    a.emit(P.w_addi(23, 20, XR_LACC, P.TY_U32))
    a.emit(P.w_mov_reg2ram(23, 7))

    # Convex weights in Q12 with round-to-nearest AND zero-overflow guard!
    #   If l_new >= 0x80000 (2048.0 in Q8), shift both l_old_s & l_new right by 4 first!
    a.emit(P.w_mov_imm(23, 0x80000))
    a.emit(P.w_cmp(7, 23, P.CMP_LT, P.TY_U32))
    a.jc("div_noshift")
    a.emit(P.w_shri(6, 6, 4, P.TY_U32))
    a.emit(P.w_shri(7, 7, 4, P.TY_U32))
    a.label("div_noshift")
    # num = (l_old_s << 12) + (l_new >> 1)  (round-to-nearest!)
    a.emit(P.w_shli(24, 6, 12))
    a.emit(P.w_shri(25, 7, 1, P.TY_U32))
    a.emit(P.w_add(24, 24, 25, P.TY_U32))
    a.emit(P.w_div(28, 25, 24, 7, P.TY_U32))    # X28 = w_old_q12 in [0..4096]
    a.emit(P.w_mov_imm(5, 4096))
    a.emit(P.w_sub(5, 5, 28, P.TY_S32))         # X5  = w_cur_q12 = 4096 - w_old_q12
    a.emit(P.w_cvt_s32_f16(28, 28, exp=12))     # X28 = FP16(w_old)
    a.emit(P.w_cvt_s32_f16(5, 5, exp=12))       # X5  = FP16(w_cur)

    # Scale head h in-place: UB[bank0+h] *= w_old, UB[bank1+h] *= w_cur
    a.emit(P.w_vsemad_f16(21, 21, 28, 16, 15))
    a.emit(P.w_vsemad_f16(22, 22, 5, 16, 15))
    a.emit(P.w_bar())

    # Next head
    a.emit(P.w_addi(20, 20, 4, P.TY_U32))
    a.emit(P.w_addi(21, 21, 256, P.TY_U32))
    a.emit(P.w_addi(22, 22, 256, P.TY_U32))
    a.emit(P.w_cmpi(20, 64, P.CMP_LT, P.TY_U32))
    a.jc("head_loop")

    # 5) Store merged [16, 128] S16 via vvasltc (bank0 + bank1) * 256 -> TEMP[dst]
    a.label("merge_store")
    a.emit(P.w_mov_raml2reg(20, XR_P))
    a.emit(P.w_mov_raml2reg(21, XR_LAST_P))
    a.emit(P.w_mov_imm(11, TEMP_OP))     # final page writes directly to pv output slot 24576!
    a.emit(P.w_cmp(20, 21, P.CMP_EQ, P.TY_U32))
    a.jc("dst_ready")
    a.emit(P.w_mov_imm(11, TEMP_OACC))   # intermediate pages write to O_acc (0x5A000)
    a.label("dst_ready")

    a.emit(P.w_mov_imm(4, 2048))
    a.emit(P.w_mov_imm(12, 0xA0000000))
    a.emit(P.w_mov_imm(13, 0x28000000))
    a.emit(P.w_mov_imm(15, 0x28080000))  # 0x28000000 + 524288 (bank 1!)
    a.emit(P.w_vvasltc(12, 13, 15, 4, mask_en=0))
    a.emit(P.w_dstr(P.BASE_TEMP, 11, src_udt=0))
    a.emit(P.w_enew(1))
    a.emit(P.w_eset(P.PIPE_V, 1))
    a.emit(P.w_ewait(P.PIPE_UBM, 1))

    # Free all 4 bank groups & drain all pipes (exact mirror of q_rope [2971..2991])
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


def compile_n1_paged16k(
    donor_om: Path | str = DONOR_N1_OM,
    output_om: Path | str | None = None,
) -> bytes:
    """Compile donor layer0_ctx256/inst.om into Paged Online-Softmax 16K+ OM."""
    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    assert len(W) == 5904, f"Unexpected donor word count: {len(W)}"

    # Append 432 B Merge GLP to param_head (already 16B-aligned: 0x1b40060 % 16 == 0)
    assert len(ph) % 16 == 0
    merge_glp_off = len(ph)
    new_ph = ph + _make_merge_glp(ph)
    assert len(new_ph) % 16 == 0

    # TEMP protection patches
    W[1788] = P.w_mov_imm(1, TEMP_VCUR)
    W[1892] = P.w_mov_imm(0, TEMP_VCUR)
    W[2190] = P.w_mov_imm(1, TEMP_VCUR)
    W[3143] = P.w_mov_imm(5, TEMP_KCUR)
    W[3251] = P.w_mov_imm(0, TEMP_KCUR)
    W[3369] = P.w_mov_imm(1, TEMP_KCUR)
    W[3745] = P.w_mov_imm(3, TEMP_MASKED)
    W[3864] = P.w_mov_imm(0, TEMP_MASKED)

    out: List[int] = []
    gmap: Dict[int, int] = {}

    # 1) N00..N17 [0..1958)
    for k in range(0, 1958):
        gmap[k] = k
    out.extend(W[0:1958])

    # 2) N21 (dual tail_mask + hist_mask!) + N22..N30 [2255..3317)
    n21_new = len(out)
    out.extend(_build_n21_dual_mask(W[2255:2345], n21_new))
    n22_new = len(out)
    for k in range(2345, 3317):
        gmap[k] = n22_new + (k - 2345)
    out.extend(P.relocate_slice(W[2345:3317], 2345, n22_new))

    # 3) Loop prologue: save k/v pool bases, ldxr.inout_base page_ctrl (272B -> 0x1000), p=0, last_p=active-1
    pro = P.AsmBuilder(len(out))
    pro.emit(P.w_mov_raml2reg(20, 0x128))
    pro.emit(P.w_mov_reg2raml(XR_K_LO, 20))
    pro.emit(P.w_mov_reg2spr(15, 20))
    pro.emit(P.w_mov_raml2reg(21, 0x12C))
    pro.emit(P.w_mov_reg2raml(XR_K_HI, 21))
    pro.emit(P.w_mov_reg2spr(19, 21))
    pro.emit(P.w_mov_raml2reg(20, 0x130))
    pro.emit(P.w_mov_reg2raml(XR_V_LO, 20))
    pro.emit(P.w_mov_raml2reg(21, 0x134))
    pro.emit(P.w_mov_reg2raml(XR_V_HI, 21))
    # ldxr.inout_base 272 bytes (16B-aligned >= 8 + 64*4) from k_pool+0 -> XRAM[0x1000]
    pro.emit(P.w_mov_imm(20, XR_CTRL))
    pro.emit(P.w_mov_imm(21, 0))
    pro.emit(P.w_mov_imm(22, 272))
    pro.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
    pro.emit(P.w_enew(0))
    pro.emit(P.w_eset(P.PIPE_XR, 0))
    pro.emit(P.w_ewait(P.PIPE_S, 0))
    # p = 0; last_p = active_pages - 1
    pro.emit(P.w_mov_imm(20, 0))
    pro.emit(P.w_mov_reg2raml(XR_P, 20))
    pro.emit(P.w_mov_raml2reg(21, XR_CTRL))
    pro.emit(P.w_subi(21, 21, 1, P.TY_U32))
    pro.emit(P.w_mov_reg2raml(XR_LAST_P, 21))
    out.extend(pro.finish())

    # 4) Loop header: pid = page_table[p], v_off = pid*stride, k_off = 4096 + v_off
    loop_head = len(out)
    lh = P.AsmBuilder(loop_head)
    lh.emit(P.w_mov_raml2reg(20, XR_P))
    lh.emit(P.w_muli(21, 20, 4, P.TY_U32))
    lh.emit(P.w_addi(21, 21, XR_CTRL + 8, P.TY_U32))
    lh.emit(P.w_mov_rram2reg(22, 21))
    lh.emit(P.w_mov_raml2reg(23, XR_CTRL + 4))
    lh.emit(P.w_mul(24, 22, 23, P.TY_U32))
    lh.emit(P.w_mov_reg2raml(XR_V_OFF, 24))
    lh.emit(P.w_addi(25, 24, 4096, P.TY_U32))
    lh.emit(P.w_mov_reg2raml(XR_K_OFF, 25))
    out.extend(lh.finish())

    # 5) Loop body (allocbg sum == 1+1+1+1+4+4+4+4+4 == 24 == 0 mod 8!):
    #    N18 k_cache(1), N19 v_cache(1), N20 v_append(1), N31 k_append(1),
    #    N32 qk(4), N33 paged_mask_add(4), N34 instrumented_softmax(4), N35 pv(4), Merge(4)
    out.extend(_patch_spr15_19(W[1958:2048], 2008 - 1958, XR_K_LO, XR_K_HI, XR_K_OFF, len(out), "k"))
    out.extend(_patch_spr15_19(W[2048:2138], 2098 - 2048, XR_V_LO, XR_V_HI, XR_V_OFF, len(out), "v"))
    out.extend(P.relocate_slice(W[2138:2255], 2138, len(out)))
    out.extend(P.relocate_slice(W[3317:3738], 3317, len(out)))  # N31 k_append + N32 qk
    out.extend(_build_n33_paged_mask_add(W[3738:3862], 3738, len(out)))
    out.extend(_build_n34_instrumented_softmax(W[3862:3974], 3862, len(out)))
    out.extend(P.relocate_slice(W[3974:4324], 3974, len(out)))  # N35 pv
    out.extend(_build_online_softmax_merge_node(len(out), merge_glp_off))

    # 6) Loop tail: p += 1; if p < active_pages: jc loop_head
    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, XR_P))
    lt.emit(P.w_addi(20, 20, 1, P.TY_U32))
    lt.emit(P.w_mov_reg2raml(XR_P, 20))
    lt.emit(P.w_mov_raml2reg(21, XR_CTRL))
    lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32))
    lt.emit(P.w_jc(loop_head * P.WORD))
    out.extend(lt.finish())

    # 7) N36..end [4324..5904)
    n36_new = len(out)
    for k in range(4324, 5904):
        gmap[k] = n36_new + (k - 4324)
    out.extend(P.relocate_slice(W[4324:5904], 4324, n36_new, global_target_map=gmap))
    out[0:1958] = P.relocate_slice(W[0:1958], 0, 0, global_target_map=gmap)

    if len(out) % 2 != 0:
        out.append(P.w_nop())

    om = P.pack_om(
        new_ph,
        out,
        item,
        NEW_TMP_SZ,
        orig_tmp_buf_size=info.tmp_buf_size,
        crc=info.crc or 0,
        rsv2=info.rsv2 or 0,
    )
    if output_om is not None:
        p = Path(output_om)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(om)
    return om


if __name__ == "__main__":
    dest = Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged")) / "layer0_ctx256_paged16k.om"
    om = compile_n1_paged16k(DONOR_N1_OM, dest)
    print(f"Compiled {dest} ({len(om)} B, tmp_buf_size={NEW_TMP_SZ} B)")
