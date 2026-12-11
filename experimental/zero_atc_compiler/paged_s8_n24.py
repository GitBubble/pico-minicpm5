#!/usr/bin/env python3
"""Unified Native-S8 PagedAttention Compiler for MiniCPM5-1B on Hi3403 / SS928V100.

Compiles ALL THREE Phase-3 Native-S8 models from unmodified `decode.om` (ZERO ATC, ZERO weight repacking),
all sharing the exact same Native-S8 `PagedKVPoolS8` (261,888 B / layer / page = 2x smaller MMZ -> 32K in
384 MB, 2x less DDR KV bandwidth, ZERO FP16->S8 re-quantization, ZERO `k_exp/v_exp/N757/N762`!):

  1. `models/decode_paged16k_s8.om`      (B=1  Native-S8 Decode, direct 6,144 B S8 KV export)
  2. `models/verify_b8_paged16k_s8.om`   (W=16 Cube + B=8 Native-S8 Attention/Vector Verifier,
                                          QK M=64, PV M=64x1, direct 49,152 B S8 KV export +
                                          8x24,576 B FP32 next_hidden feeding head_flat_b8.om zero-copy!)
  3. `models/prefill_b32_paged16k_s8.om` (W=32 Cube + B=32 Native-S8 Prefill, 2-chunk QK M=128 / PV M=64x2
                                          sharing 1x S8 KV page load per 32 tokens, 8.0 MiB constant TEMP,
                                          direct 196,608 B S8 KV export!)

Shared Native-S8 Pool ABI (`PagedKVPoolS8`):
  PAGE_SLOTS        = 1023
  LAYER_KV_S8       = 2 * 1023 * 128 = 261,888 B (0x3FF00)
  PAGE_STRIDE_24_S8 = 24 * 261,888 = 6,285,312 B (host aligns to 4096 -> 6,287,360 B)
  K_POOL_HDR_BYTES  = 8192 B:
      [0..272)      : page_ctrl = u32 active_pages, u32 page_stride_24_s8, u32 page_table[0..63]
      [272..276)    : u32 tail_len (used by verify_b8 & prefill_b32; ignored by decode_s8)
      [4096..8192)  : hist_mask FP32[1024] (1023 zeros + slot 1023 = -64.0)
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List, Sequence

try:
    from . import pico_isa as P
    from . import paged_attn_n24 as N24
    from . import paged_prefill_b16_n24 as B16
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]
    import paged_prefill_b16_n24 as B16  # type: ignore[no-redef]

PAGE_SLOTS = N24.PAGE_SLOTS                  # 1023
LAYER_KV_S8 = 2 * PAGE_SLOTS * 128           # 261,888 B (HALF of FP16 523,776 B!)
PAGE_STRIDE_24_S8 = 24 * LAYER_KV_S8         # 6,285,312 B (host aligns to 4096 -> 6,287,360 B)
K_POOL_HDR_BYTES = N24.K_POOL_HDR_BYTES      # 8192

OUT_DIR = Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged"))


def _eq(a: int, b: int) -> bool:
    return (a & 0x7FFFFFFFFFFFFFFF) == (b & 0x7FFFFFFFFFFFFFFF)


def _patch_imm32(word: int, new_imm: int) -> int:
    """Replace bits [62:31] (32-bit immediate) while preserving opcode/regs/type and fixing bit-63 parity."""
    return P.w_parity((word & ~(0xFFFFFFFF << 31)) | ((new_imm & 0xFFFFFFFF) << 31))


def _encode_hwc(H: int, W: int, C: int = 1) -> tuple[int, int]:
    return ((H & 0xFF) << 24) | (W & 0xFFFF), (C << 8) | (H >> 8)


def _encode_2d_stride_16b(H: int, W: int, hs_override: int | None = None, dtype: int = 0x08) -> tuple[int, int]:
    assert (W * 2) % 16 == 0
    ws = (W * 2) // 16
    hs = hs_override if hs_override is not None else (H * ws)
    return ((hs & 0xFF) << 24) | ((ws & 0xFFFF) << 8) | dtype, hs >> 8


def _encode_2d_stride_s8(H: int, W: int, hs_override: int | None = None, dtype: int = 0x06) -> tuple[int, int]:
    assert W % 16 == 0
    ws = W // 16
    hs = hs_override if hs_override is not None else (H * ws)
    return ((hs & 0xFF) << 24) | ((ws & 0xFFFF) << 8) | dtype, hs >> 8


def _fmt_for_W(lo: int, W_conv: int) -> tuple[int, int]:
    mode = lo & 0xFF
    assert W_conv in (16, 32)
    gran = (W_conv * 2) // 16  # 2 for W=16, 4 for W=32
    if mode in (0x08, 0x0A):
        return (gran << 24) | (gran << 8) | mode, gran
    if mode in (0x28, 0x2A):
        bstride = W_conv * 2   # 32 for W=16, 64 for W=32
        return (bstride << 24) | (bstride << 8) | mode, W_conv
    raise ValueError(f"Unsupported fmt word: {lo:#010x}")


def _bump_abg(words: List[int], target_abg: int) -> List[int]:
    return B16._bump_abg(words, target_abg)


def _load_donor_n04() -> tuple[List[int], bytes]:
    _, ph_n1, _, _, wb_n1 = P.writer.decompose(str(N24.DONOR_N1_OM))
    W_n1 = [struct.unpack("<Q", b)[0] for b in wb_n1]
    s_n1 = [i for i, w in enumerate(W_n1) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    n04 = W_n1[s_n1[4]:s_n1[5]]
    assert len(n04) == 69
    return n04, ph_n1


# ============================================================================
# Shared Native-S8 Building Blocks (ALL Silicon-Verified Bit-Exact!)
# ============================================================================

def make_s8_load_1l_glp(n04_tmpl: Sequence[int], ph_n1: bytes) -> bytes:
    """240 B GLP for silicon-verified 0.074 ms raw S8 1-layer KV page load:
      src (BASE_INOUT): [C=2, H=1023, W=64] raw 16-bit (261,888 B), H_stride = 1023*8 (130,944 B)
      dst (BASE_TEMP) : [C=2, H=1023, W=64] raw 16-bit (261,888 B), H_stride = 1024*8 (131,072 B)
    """
    old_g = (n04_tmpl[12] >> 31) & 0xFFFFFFFF
    blob = bytearray(ph_n1[old_g : old_g + 240])
    hwc = _encode_hwc(1023, 64, 2)
    n_el = 2 * 1023 * 64  # 130,944 = 0x1FF80
    src_st = _encode_2d_stride_16b(1023, 64, hs_override=1023 * 8, dtype=0x08)
    dst_st = _encode_2d_stride_16b(1023, 64, hs_override=1024 * 8, dtype=0x08)

    struct.pack_into("<2I", blob, 0x00, *hwc)
    struct.pack_into("<2I", blob, 0x08, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x10, 0x00000058, 0)  # 1DB1 S16 sw=0 raw 16-bit!
    struct.pack_into("<2I", blob, 0x30, *src_st)
    struct.pack_into("<2I", blob, 0x40, 0x00003C00, 0)  # scale 1.0
    struct.pack_into("<2I", blob, 0x70, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x78, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x80, 0x00580058, 0)
    struct.pack_into("<2I", blob, 0x88, 0x00000001, 0)  # pass-through mode=1
    struct.pack_into("<2I", blob, 0xC8, *hwc)
    struct.pack_into("<2I", blob, 0xD8, *dst_st)
    return bytes(blob)


def build_s8_load_1l_node(
    n04_tmpl: Sequence[int],
    s8_glp_off: int,
    new_start: int,
    base_lo_xr: int,
    base_hi_xr: int,
    off_xr: int,
    dst_temp: int,
    tag: str,
    abg: int = 4,
) -> List[int]:
    """Emit silicon-verified 0.074 ms raw S8 1-layer page loader (BASE_INOUT -> BASE_TEMP)."""
    w = list(n04_tmpl)
    dld_i = next(i for i, x in enumerate(w) if (x & 0x7F) == 0x4E)
    w[4] = P.w_mov_imm(0, 0)           # X0 = 0 offset from spr15/19!
    w[5] = P.w_mov_imm(1, dst_temp)    # X1 = TEMP_K_S8 / TEMP_V_S8
    w[12] = P.w_mov_imm(8, s8_glp_off)
    w[dld_i] = P.w_parity((w[dld_i] & ~(7 << 7)) | (P.BASE_INOUT << 7))

    # Set spr15/19 = (base_lo, base_hi) + XRAM[off_xr] right before dld!
    a = P.AsmBuilder(new_start + dld_i)
    a.emit(P.w_mov_raml2reg(20, off_xr))
    a.emit_add64_spr15_19(base_lo_xr, base_hi_xr, x_off=20, x_lo=21, x_hi=22, x_base=23, tag=tag)
    out = w[:dld_i] + a.finish() + w[dld_i:]
    return _bump_abg(out, abg)


def _patch_g2_blob(orig_g2: bytes, B_tok: int, dst_hs_granules: int | None = None) -> bytes:
    """Patch k_app/v_app part-2 GLP (432 B) for [C=2, H=B_tok, W=128] S16 -> S8.
    If dst_hs_granules is None, keeps original H_stride = 1024*8 (131,072 B) for tail-page scatter!
    If dst_hs_granules is given (e.g. B_tok*8), packs [2, B_tok, 128] S8 contiguously for host export!
    """
    b2 = bytearray(orig_g2)
    assert len(b2) == 432
    hwc = _encode_hwc(B_tok, 128, 2)
    n_el = 2 * B_tok * 128
    in_st = _encode_2d_stride_16b(B_tok, 128, dtype=0x08)
    struct.pack_into("<2I", b2, 0x000, *hwc)
    struct.pack_into("<2I", b2, 0x008, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", b2, 0x030, *in_st)
    struct.pack_into("<2I", b2, 0x078, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", b2, 0x188, *hwc)
    if dst_hs_granules is not None:
        dst_st = _encode_2d_stride_s8(B_tok, 128, hs_override=dst_hs_granules, dtype=0x06)
        struct.pack_into("<2I", b2, 0x198, *dst_st)
    return bytes(b2)


def build_s8_scatter_node(
    orig_ka_va: Sequence[int],
    orig_ph: bytes,
    B_tok: int,
    kv_q_h_t: int,
    dst_temp_or_xr: int,
    dst_is_xram: bool,
    xr_p: int,
    xr_last_p: int,
    g2_off: int,
    new_start: int,
) -> tuple[List[int], bytes]:
    """Standalone k_app/v_app Part 2 (abg=2) for tail-page S8 scatter!
    On history pages (p != last_p), jumps straight past dld/v/dstr to frvbg(0..1) so
    allocbg(2)+frvbg(0..1) stays 0 mod 8 while taking ~2 us!
    """
    assert len(orig_ka_va) == 118
    old_g2 = (orig_ka_va[56] >> 31) & 0xFFFFFFFF
    b2 = _patch_g2_blob(orig_ph[old_g2 : old_g2 + 432], B_tok, dst_hs_granules=None)

    head = list(orig_ka_va[:4])   # fset, fset, actva(0), allocbg(2)
    tail = list(orig_ka_va[52:])  # [0]=src(X1), [4]=g2(X5), [21]=n_el(X3), [35]=dstr, [37]=frvbg(0)
    assert _eq(tail[21], P.w_mov_imm(3, 256))
    assert (tail[35] & 0x7F) == 0x52
    assert (tail[37] & 0x7F) == 0x30

    tail[0] = P.w_mov_imm(1, kv_q_h_t)
    tail[4] = P.w_mov_imm(5, g2_off)
    tail[21] = P.w_mov_imm(3, 2 * B_tok * 128)
    dst_mov = P.w_mov_raml2reg(0, dst_temp_or_xr) if dst_is_xram else P.w_mov_imm(0, dst_temp_or_xr)

    # Guard sits at [4..8), dst_mov at [8], tail starts at [9], so frvbg(0) is at 9 + 37 = 46!
    skip_target = (new_start + 9 + 37) * P.WORD
    guard = [
        P.w_mov_raml2reg(20, xr_p),
        P.w_mov_raml2reg(21, xr_last_p),
        P.w_cmp(20, 21, P.CMP_NE, P.TY_U32),
        P.w_jc(skip_target),
    ]
    return head + guard + [dst_mov] + tail, b2


def build_s8_export_node(
    orig_ka_va: Sequence[int],
    orig_ph: bytes,
    B_tok: int,
    kv_q_h_t: int,
    xr_out_lo: int,
    xr_out_hi: int,
    layer_byte_off: int,
    g2_off: int,
    new_start: int,
    tag: str,
    abg: int = 2,
) -> tuple[List[int], bytes]:
    """Standalone k_app/v_app Part 2 writing contiguous [2, B_tok, 128] S8 directly to
    out[0]/out[1] + layer_byte_off via BASE_INOUT — ZERO k_exp/v_exp/N757/N762!
    """
    assert len(orig_ka_va) == 118
    old_g2 = (orig_ka_va[56] >> 31) & 0xFFFFFFFF
    b2 = _patch_g2_blob(orig_ph[old_g2 : old_g2 + 432], B_tok, dst_hs_granules=B_tok * 8)

    head = list(orig_ka_va[:4])
    tail = list(orig_ka_va[52:])
    assert _eq(tail[21], P.w_mov_imm(3, 256))
    assert (tail[35] & 0x7F) == 0x52

    tail[0] = P.w_mov_imm(1, kv_q_h_t)
    tail[4] = P.w_mov_imm(5, g2_off)
    tail[21] = P.w_mov_imm(3, 2 * B_tok * 128)
    tail[35] = P.w_parity((tail[35] & ~(7 << 7)) | (P.BASE_INOUT << 7))

    # Set X0 = 0 (offset from spr15/19) and spr15/19 = out_base + layer_byte_off right before tail!
    a = P.AsmBuilder(new_start + 4)
    a.emit(P.w_mov_imm(0, 0))
    a.emit(P.w_mov_imm(20, layer_byte_off))
    a.emit_add64_spr15_19(xr_out_lo, xr_out_hi, x_off=20, x_lo=21, x_hi=22, x_base=23, tag=tag)
    words = head + a.finish() + tail
    return _bump_abg(words, abg), b2


# ============================================================================
# Model 1: decode_paged16k_s8.om (B=1 Native-S8 Decode)
# ============================================================================

def compile_decode_paged16k_s8(
    donor_om: Path | str = N24.DONOR_N24_OM,
    output_om: Path | str = OUT_DIR / "decode_paged16k_s8.om",
) -> Path:
    """Compile full 24-layer decode.om into Native-S8 decode_paged16k_s8.om."""
    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    assert len(W) == 122624

    n04_tmpl, ph_n1 = _load_donor_n04()
    new_ph = bytearray(ph)
    assert len(new_ph) % 16 == 0

    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            if len(new_ph) % 16:
                new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
        return off

    merge_glp_off = append_ph(N24._make_merge_glp(ph_n1))
    s8_load_glp_off = append_ph(make_s8_load_1l_glp(n04_tmpl, ph_n1))

    # Extra XRAM slots for out[0]/out[1] base addresses (immediately after N24's XR_LACC 0x1200..0x1240!)
    XR_OUT0_LO = 0x1240
    XR_OUT0_HI = 0x1244
    XR_OUT1_LO = 0x1248
    XR_OUT1_HI = 0x124C

    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    vmax_sites = [i for i, w in enumerate(W) if (w & 0x7F) == 0x3A]
    assert len(vmax_sites) == 24
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))

    layers = []
    for L in range(24):
        sm = max(idx for idx, s in enumerate(starts) if s < vmax_sites[L])
        ka, qk, sc, ma = sm - 4, sm - 3, sm - 2, sm - 1
        va = next(k for k in range(sm + 1, sm + 10) if (nrange(k)[1] - nrange(k)[0]) == 118)
        pv, rc = va + 1, va + 2
        layers.append((L, ka, qk, sc, ma, sm, va, pv, rc))

    # Build extended N012 that ALSO saves out[0] (0x148/14C) & out[1] (0x150/154) into XRAM!
    def build_n12_s8(n12_words: Sequence[int], new_start: int) -> List[int]:
        ins_pos = 72
        a = P.AsmBuilder(new_start + ins_pos)
        for pipe in (P.PIPE_DLD, P.PIPE_UBT, P.PIPE_DST):
            a.emit(P.w_enew(7)); a.emit(P.w_eset(pipe, 7)); a.emit(P.w_ewait(P.PIPE_S, 7))
        for src, dst in (
            (0x138, N24.XR_K_LO), (0x13C, N24.XR_K_HI),
            (0x140, N24.XR_V_LO), (0x144, N24.XR_V_HI),
            (0x148, XR_OUT0_LO),  (0x14C, XR_OUT0_HI),
            (0x150, XR_OUT1_LO),  (0x154, XR_OUT1_HI),
        ):
            a.emit(P.w_mov_raml2reg(4, src))
            a.emit(P.w_mov_reg2raml(dst, 4))
        a.emit(P.w_mov_raml2reg(4, N24.XR_K_LO)); a.emit(P.w_mov_reg2spr(15, 4))
        a.emit(P.w_mov_raml2reg(4, N24.XR_K_HI)); a.emit(P.w_mov_reg2spr(19, 4))
        a.emit(P.w_mov_imm(20, N24.XR_CTRL)); a.emit(P.w_mov_imm(21, 0)); a.emit(P.w_mov_imm(22, 272))
        a.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
        a.emit(P.w_enew(7)); a.emit(P.w_eset(P.PIPE_XR, 7)); a.emit(P.w_ewait(P.PIPE_S, 7))
        a.emit(P.w_mov_raml2reg(20, N24.XR_CTRL)); a.emit(P.w_subi(20, 20, 1, P.TY_U32))
        a.emit(P.w_mov_reg2raml(N24.XR_LAST_P, 20))
        a.emit(P.w_mov_imm(5, 4096))
        a.emit_add64_spr15_19(N24.XR_K_LO, N24.XR_K_HI, x_off=5, x_lo=4, x_hi=6, x_base=7, tag="hmask_s8")
        a.emit(P.w_mov_imm(3, N24.TEMP_HMASK))
        a.emit(P.w_mov_imm(1, 0)); a.emit(P.w_mov_imm(4, 0)); a.emit(P.w_mov_imm(5, 0x80000000)); a.emit(P.w_mov_imm(6, 0))
        a.extend(n12_words[63:72])
        return list(n12_words[:ins_pos]) + a.finish() + list(n12_words[ins_pos:])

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

    # Skip ALL k_exp/v_exp (len==71, abg=8) + N18 (abg=8) + N24 (abg=8) + N757 (abg=1) + N762 (abg=1)!
    skip_nodes = {18, 24, 757, 762}
    for k in range(len(starts)):
        if (nrange(k)[1] - nrange(k)[0]) == 71:
            skip_nodes.add(k)
    assert len(skip_nodes) == 4 + 47, f"Expected 47 k_exp/v_exp + 4 nodes, got {len(skip_nodes)}"

    # 1) Prologue + N00..N10 (skip N11 v_exp_L0 which is in skip_nodes!)
    s12, e12 = nrange(12)
    emit_raw_slice(0, starts[0], defer_global=True)
    for k in range(0, 12):
        if k in skip_nodes:
            continue
        s, e = nrange(k)
        emit_raw_slice(s, e)

    # 2) Extended N012
    out.extend(build_n12_s8(W[s12:e12], len(out)))

    # 3) Walk N13..end across all 24 layers
    cur_node = 13
    for (L, ka, qk, sc, ma, sm, va, pv, rc) in layers:
        while cur_node < ka:
            if cur_node in skip_nodes:
                cur_node += 1
                continue
            s, e = nrange(cur_node)
            emit_raw_slice(s, e)
            cur_node += 1

        # Hoist L>=1 MID[sm+1 .. va) before page loop (skipping k_exp/v_exp/N757/N762!)
        if L >= 1:
            mids = [mk for mk in range(sm + 1, va) if mk not in skip_nodes]
            vp = next(k for k in mids if (nrange(k)[1] - nrange(k)[0]) == 177)
            vr, vq = vp + 1, vp + 2
            for mk in mids:
                ms, me = nrange(mk)
                mw = list(W[ms:me])
                if mk == vp:
                    mw[31] = P.w_mov_imm(3, N24.TEMP_VFLAT)
                elif mk == vr:
                    mw[4] = P.w_mov_imm(0, N24.TEMP_VFLAT)
                    if L != 19:
                        mw[5] = P.w_mov_imm(1, N24.TEMP_VRESH)
                elif mk == vq:
                    if L != 19:
                        mw[3] = P.w_mov_imm(1, N24.TEMP_VRESH)
                    mw[4] = P.w_mov_imm(2, N24.TEMP_VCUR)
                out.extend(P.relocate_slice(mw, ms, len(out)))

        kas, kae = nrange(ka)
        vas, vae = nrange(va)
        orig_k_s8 = (W[kas + 4] >> 31) & 0xFFFFFFFF
        orig_v_s8 = (W[vas + 4] >> 31) & 0xFFFFFFFF
        k_cur_t = (W[kas + 52] >> 31) & 0xFFFFFFFF
        v_cur_t = ((W[vas + 52] >> 31) & 0xFFFFFFFF) if L == 0 else N24.TEMP_VCUR

        # Direct Native-S8 export to out[0] + L*256 & out[1] + L*256 (abg=2, except L23 abg=3 to balance -N757-N762!)
        exp_abg = 3 if L == 23 else 2
        go = append_ph(b"")
        ew, eb = build_s8_export_node(W[kas:kae], ph, 1, k_cur_t, XR_OUT0_LO, XR_OUT0_HI, L * 256, go, len(out), f"dkeL{L}", abg=exp_abg)
        append_ph(eb); out.extend(ew)
        go = append_ph(b"")
        ew, eb = build_s8_export_node(W[vas:vae], ph, 1, v_cur_t, XR_OUT1_LO, XR_OUT1_HI, L * 256, go, len(out), f"dveL{L}", abg=exp_abg)
        append_ph(eb); out.extend(ew)

        # Page loop init: p = 0
        lp_init = P.AsmBuilder(len(out))
        lp_init.emit(P.w_mov_imm(20, 0)); lp_init.emit(P.w_mov_reg2raml(N24.XR_P, 20))
        out.extend(lp_init.finish())

        loop_head = len(out)
        lh = P.AsmBuilder(loop_head)
        lh.emit(P.w_mov_raml2reg(20, N24.XR_P))
        lh.emit(P.w_muli(21, 20, 4, P.TY_U32))
        lh.emit(P.w_addi(21, 21, N24.XR_CTRL + 8, P.TY_U32))
        lh.emit(P.w_mov_rram2reg(22, 21))
        lh.emit(P.w_mov_raml2reg(23, N24.XR_CTRL + 4))
        lh.emit(P.w_mul(24, 22, 23, P.TY_U32))
        if L > 0:
            lh.emit(P.w_addi(24, 24, L * LAYER_KV_S8, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(N24.XR_V_OFF, 24))
        lh.emit(P.w_addi(25, 24, K_POOL_HDR_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(N24.XR_K_OFF, 25))
        out.extend(lh.finish())

        # Loop body (abg = 4 + 2 + 4 + 1 + 4 + 1 + 4 + 2 + 6 + 4 = 32 == 0 mod 8!)
        # IMPORTANT: Load V AFTER Softmax (NOT before QK!), because in decode.om L0 orig_v_s8
        # (0xc1f000) overlaps orig_k_s8 (0xc17000..0xc57000)!
        # 1) Raw S8 1-layer K load directly into orig_k_s8 (0.074 ms!)
        out.extend(build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), N24.XR_K_LO, N24.XR_K_HI, N24.XR_K_OFF, orig_k_s8, f"skL{L}", abg=4))

        # 2) Tail-only S8 K scatter into orig_k_s8 + 130944 (slot 1023!)
        go = append_ph(b"")
        ksw, ksb = build_s8_scatter_node(W[kas:kae], ph, 1, k_cur_t, orig_k_s8 + 130944, False, N24.XR_P, N24.XR_LAST_P, go, len(out))
        append_ph(ksb); out.extend(ksw)

        # 3) QK, Scale, MaskAdd, Softmax (unmodified QK/Scale, paged MaskAdd/Softmax!)
        qks, qke = nrange(qk); out.extend(P.relocate_slice(W[qks:qke], qks, len(out)))
        scs, sce = nrange(sc); out.extend(P.relocate_slice(W[scs:sce], scs, len(out)))
        mas, mae = nrange(ma); out.extend(N24._build_paged_mask_add_24(W[mas:mae], len(out)))
        sms, sme = nrange(sm); out.extend(N24._build_instrumented_softmax_24(W[sms:sme], len(out)))

        # 4) Raw S8 1-layer V load directly into orig_v_s8 (0.074 ms!) + Tail-only S8 V scatter!
        out.extend(build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), N24.XR_V_LO, N24.XR_V_HI, N24.XR_V_OFF, orig_v_s8, f"svL{L}", abg=4))
        go = append_ph(b"")
        vsw, vsb = build_s8_scatter_node(W[vas:vae], ph, 1, v_cur_t, orig_v_s8 + 130944, False, N24.XR_P, N24.XR_LAST_P, go, len(out))
        append_ph(vsb); out.extend(vsw)

        # 5) PV -> TEMP_OP + Online-Softmax Merge
        pvs, pve = nrange(pv)
        pvw = list(W[pvs:pve]); pvw[35] = P.w_mov_imm(2, N24.TEMP_OP); pvw[36] = P.w_mov_imm(3, N24.TEMP_OP)
        out.extend(P.relocate_slice(pvw, pvs, len(out)))
        out.extend(N24._build_merge_node_24(len(out), merge_glp_off))

        # Loop tail
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, N24.XR_P)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(N24.XR_P, 20))
        lt.emit(P.w_mov_raml2reg(21, N24.XR_CTRL)); lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(loop_head * P.WORD))
        out.extend(lt.finish())

        # reshape_ctx reading TEMP_OP
        rcs, rce = nrange(rc)
        rcw = list(W[rcs:rce]); rcw[4] = P.w_mov_imm(0, N24.TEMP_OP)
        out.extend(P.relocate_slice(rcw, rcs, len(out)))
        cur_node = rc + 1

    # Emit remaining post-L23 nodes + epilogue
    while cur_node < len(starts):
        s, e = nrange(cur_node)
        emit_raw_slice(s, e)
        cur_node += 1

    out[0:starts[0]] = P.relocate_slice(W[0:starts[0]], 0, 0, global_target_map=gmap)
    if len(out) % 2:
        out.append(P.w_nop())

    om = P.pack_om(bytes(new_ph), out, item, info.tmp_buf_size, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    dest = Path(output_om)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(f"[S8-Decode] Compiled {dest}: {len(W):,}w -> {len(out):,}w, size={len(om):,} B, tmp={info.tmp_buf_size:,} B")
    return dest


# ============================================================================
# Generalized W=16 / W=32 Node Patchers (Shared by verify_b8 & prefill_b32!)
# ============================================================================

def patch_conv177_W(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_temp: int,
    out_temp: int,
    new_glp_off: int,
    new_start: int,
    W_conv: int,
    abg: int = 3,
    is_down_w32: bool = False,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 177 and W_conv in (16, 32)
    old_glp = (orig_words[4] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 608])

    w_shape = (1 << 24) | W_conv
    w_shape16 = (1 << 24) | (W_conv << 4)
    for off in (0x000, 0x008, 0x070, 0x098, 0x0A8, 0x150):
        lo, hi = struct.unpack_from("<2I", blob, off)
        assert lo == 0x01000001
        struct.pack_into("<2I", blob, off, w_shape, hi)
    lo, hi = struct.unpack_from("<2I", blob, 0x0A0)
    assert lo == 0x01000010
    struct.pack_into("<2I", blob, 0x0A0, w_shape16, hi)

    in_lo, in_hi = struct.unpack_from("<2I", blob, 0x030)
    new_in_lo, _ = _fmt_for_W(in_lo, W_conv)
    struct.pack_into("<2I", blob, 0x030, new_in_lo, in_hi)

    out_lo, out_hi = struct.unpack_from("<2I", blob, 0x080)
    new_out_lo, step_mult = _fmt_for_W(out_lo, W_conv)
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
                w[idx] = P.w_mov_imm(reg, w_shape); patched += 1
            elif imm == 0x01000010:
                w[idx] = P.w_mov_imm(reg, w_shape16); patched += 1
    assert patched == 13
    old_step = (w[121] >> 31) & 0xFFFFFFFF
    w[121] = P.w_addi(18, 18, old_step * step_mult, P.TY_U32)
    w[125] = P.w_jc((new_start + 103) * P.WORD)

    if is_down_w32:
        # Silicon-verified bit-exact W=32 down_proj (k_x = 2 BG, w_ub = 0x80000, abg >= 4)!
        assert abg >= 4
        assert ((w[106] >> 31) & 0xFFFFFFFF) == 0x40000 and ((w[128] >> 31) & 0xFFFFFFFF) == 0x40000
        w[106] = _patch_imm32(w[106], 0x80000)
        w[128] = _patch_imm32(w[128], 0x80000)

    w = _bump_abg(w, abg)
    return w, bytes(blob)


def patch_gate157_silu70_W(
    gate_words: Sequence[int],
    silu_words: Sequence[int],
    orig_ph: bytes,
    in_temp: int,
    out_temp: int,
    gate_glp_off: int,
    silu_glp_off: int,
    gate_start: int,
    W_conv: int,
) -> tuple[List[int], List[int], bytes, bytes]:
    assert len(gate_words) == 157 and len(silu_words) == 70 and W_conv in (16, 32)
    g_old = (gate_words[4] >> 31) & 0xFFFFFFFF
    s_old = (silu_words[7] >> 31) & 0xFFFFFFFF
    g_blob = bytearray(orig_ph[g_old : g_old + 608])
    s_blob = bytearray(orig_ph[s_old : s_old + 432])

    w_shape = (1 << 24) | W_conv
    w_shape16 = (1 << 24) | (W_conv << 4)
    for off in (0x000, 0x008, 0x070, 0x098, 0x0A8, 0x150):
        lo, hi = struct.unpack_from("<2I", g_blob, off)
        struct.pack_into("<2I", g_blob, off, w_shape, hi)
    lo, hi = struct.unpack_from("<2I", g_blob, 0x0A0)
    assert lo == 0x01000010
    struct.pack_into("<2I", g_blob, 0x0A0, w_shape16, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", g_blob, off)
        nlo, _ = _fmt_for_W(lo, W_conv)
        struct.pack_into("<2I", g_blob, off, nlo, hi)

    n_el = 4608 * W_conv
    for off in (0x000, 0x070):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        struct.pack_into("<2I", s_blob, off, w_shape, hi)
    for off in (0x008, 0x0A0):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        struct.pack_into("<2I", s_blob, off, (1 << 24) | n_el, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", s_blob, off)
        nlo, _ = _fmt_for_W(lo, W_conv)
        struct.pack_into("<2I", s_blob, off, nlo, hi)

    gw = list(gate_words)
    gw[4] = P.w_mov_imm(0, gate_glp_off)
    gw[30] = P.w_mov_imm(2, in_temp)
    for idx in range(len(gw)):
        if (gw[idx] & 0x7F) == 0x1C and ((gw[idx] >> 7) & 7) == 7:
            reg = (gw[idx] >> 10) & 0x3F
            imm = (gw[idx] >> 31) & 0xFFFFFFFF
            if imm == 0x01000001:
                gw[idx] = P.w_mov_imm(reg, w_shape)
            elif imm == 0x01000010:
                gw[idx] = P.w_mov_imm(reg, w_shape16)

    orig_y_ub = (gw[76] >> 31) & 0xFFFFFFFF
    if orig_y_ub == 0x2800C000:
        # Even layers: x=[0..x_sz), y=[x_sz..x_sz+n_el*2), silu_tmp=[y_end..y_end+n_el*2), w=[0x1B7400..0x200000)
        y_ub = 0x00C000 if W_conv == 16 else 0x018000
        gw[76] = P.w_mov_imm(16, 0x28000000 + y_ub)
    elif orig_y_ub == 0x281F1C00:
        # Odd layers: w=[0..0x48C00), y=[0x50000..), silu_tmp=[y_end..), x=[0x1F4000 or 0x1E8000..0x200000)
        y_ub = 0x050000
        gw[76] = P.w_mov_imm(16, 0x28000000 + y_ub)
        if W_conv == 32:
            assert ((gw[63] >> 31) & 0xFFFFFFFF) == 0x1F4000
            assert ((gw[84] >> 31) & 0xFFFFFFFF) == 0x1F4000
            gw[63] = _patch_imm32(gw[63], 0x1E8000)
            gw[84] = _patch_imm32(gw[84], 0x1E8000)
    else:
        raise AssertionError(f"Unexpected gate[76] UB base: {orig_y_ub:#010x}")

    assert _eq(gw[111], P.w_addi(16, 16, 192, P.TY_U32))
    gw[111] = P.w_addi(16, 16, 192 * W_conv, P.TY_U32)
    gw[115] = P.w_jc((gate_start + 94) * P.WORD)

    sw = list(silu_words)
    sw[4] = P.w_mov_imm(2, out_temp)
    sw[7] = P.w_mov_imm(5, silu_glp_off)
    sw[28] = P.w_mov_imm(6, n_el)
    sw[33] = P.w_mov_imm(11, y_ub)
    sw[34] = P.w_mov_imm(12, y_ub + n_el * 2)
    return gw, sw, bytes(g_blob), bytes(s_blob)


def patch_mul101_W(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in0: int,
    in1: int,
    out_t: int,
    new_glp_off: int,
    W_conv: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 101 and W_conv in (16, 32)
    old_glp = (orig_words[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 544])
    n_el = 4608 * W_conv
    w_shape = (1 << 24) | W_conv
    for off in (0x118, 0x140, 0x1B0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, w_shape, hi)
    for off in (0x008, 0x148, 0x1B8):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, hi)
    for off in (0x128, 0x170, 0x1E0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        nlo, _ = _fmt_for_W(lo, W_conv)
        struct.pack_into("<2I", blob, off, nlo, hi)

    w = list(orig_words)
    w[5] = P.w_mov_imm(1, in0)
    w[6] = P.w_mov_imm(2, in1)
    w[7] = P.w_mov_imm(3, out_t)
    w[10] = P.w_mov_imm(6, new_glp_off)
    w[36] = P.w_mov_imm(4, n_el)
    for idx in (54, 64):
        w[idx] = P.w_mov_imm(14, w_shape)
    for idx in (57, 67):
        w[idx] = P.w_mov_imm(14, (1 << 24) | n_el)
    if W_conv == 32:
        # 294,912 B per input > 256 KiB -> place bank1 at 0x80000 and bump abg 2->4!
        assert ((w[50] >> 31) & 0xFFFFFFFF) == 0x40000
        w[50] = _patch_imm32(w[50], 0x80000)
        w = _bump_abg(w, 4)
    return w, bytes(blob)


def patch_quant67_W(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
    W_conv: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 67 and W_conv in (16, 32)
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * W_conv
    w_shape = (1 << 24) | W_conv
    for off in (0x000, 0x070):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, w_shape, hi)
    for off in (0x008, 0x0A0):
        lo, hi = struct.unpack_from("<2I", blob, off)
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, hi)
    for off in (0x030, 0x080):
        lo, hi = struct.unpack_from("<2I", blob, off)
        nlo, _ = _fmt_for_W(lo, W_conv)
        struct.pack_into("<2I", blob, off, nlo, hi)
    w = list(orig_words)
    w[3] = P.w_mov_imm(1, in_t)
    w[4] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[28] = P.w_mov_imm(6, n_el)
    return w, bytes(blob)


def patch_add_W(
    orig_words: Sequence[int],
    old_start: int,
    orig_ph: bytes,
    in0: int,
    in1: int,
    out_t: int,
    new_glp_off: int,
    new_start: int,
    W_conv: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) in (95, 99) and W_conv in (16, 32)
    old_glp = (orig_words[7] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * W_conv
    w_shape = (1 << 24) | W_conv
    gran = (W_conv * 2) // 16
    for off in (0x00, 0x70):
        struct.pack_into("<2I", blob, off, w_shape, 1536 << 8)
    for off in (0x08, 0xA0):
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, 0x00000100)
    for off in (0x30, 0x80):
        lo = struct.unpack_from("<I", blob, off)[0]
        mode = lo & 0xFF
        struct.pack_into("<I", blob, off, (gran << 24) | (gran << 8) | mode)
    w = list(orig_words)
    w[7] = P.w_mov_imm(3, new_glp_off)
    w[24] = P.w_mov_imm(2, in0)
    w[25] = P.w_mov_imm(3, in1)
    w[26] = P.w_mov_imm(4, n_el)
    w[27] = P.w_mov_imm(5, out_t)
    return P.relocate_slice(w, old_start, new_start), bytes(blob)


def patch_scale83_W(
    orig_words: Sequence[int],
    old_start: int,
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
    new_start: int,
    W_conv: int,
) -> tuple[List[int], bytes]:
    assert len(orig_words) == 83 and W_conv in (16, 32)
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    n_el = 1536 * W_conv
    w_shape = (1 << 24) | W_conv
    gran = (W_conv * 2) // 16
    struct.pack_into("<2I", blob, 0x008, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x118, w_shape, 1536 << 8)
    struct.pack_into("<I",  blob, 0x128, (gran << 24) | (gran << 8) | 0x0A)
    struct.pack_into("<2I", blob, 0x140, w_shape, 1536 << 8)
    struct.pack_into("<I",  blob, 0x170, (gran << 24) | (gran << 8) | 0x08)

    w = list(orig_words)
    w[5] = P.w_mov_imm(1, in_t)
    w[6] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[35] = P.w_mov_imm(3, n_el)
    assert _eq(w[50], P.w_mov_imm(10, 1)) and _eq(w[51], P.w_mov_imm(13, 262))
    w[50] = P.w_mov_imm(10, w_shape)
    w[51] = P.w_mov_imm(13, 1536 << 8)
    assert _eq(w[53], P.w_mov_imm(10, 0x01000600))
    w[53] = P.w_mov_imm(10, (1 << 24) | n_el)
    return P.relocate_slice(w, old_start, new_start), bytes(blob)


def patch_kv_quant67_B(
    orig_words: Sequence[int],
    orig_ph: bytes,
    in_t: int,
    out_t: int,
    new_glp_off: int,
    B_tok: int,
    in_h_stride_rows: int | None = None,
) -> tuple[List[int], bytes]:
    """Patch k_quant/v_quant (67w) for [C=2, H=B_tok, W=128] S16.
    Supports in_h_stride_rows > B_tok (e.g. 16 for verify_b8 reading rows 0..7 of a 16-row transposed K/V!).
    """
    assert len(orig_words) == 67
    old_glp = (orig_words[9] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    hwc = _encode_hwc(B_tok, 128, 2)
    n_el = 2 * B_tok * 128
    in_rows = in_h_stride_rows if in_h_stride_rows is not None else B_tok
    in_st = _encode_2d_stride_16b(B_tok, 128, hs_override=in_rows * 16, dtype=0x08)
    out_st = _encode_2d_stride_16b(B_tok, 128, hs_override=B_tok * 16, dtype=0x08)

    for off in (0x000, 0x070):
        struct.pack_into("<2I", blob, off, *hwc)
    for off in (0x008, 0x0A0):
        struct.pack_into("<2I", blob, off, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x030, *in_st)
    struct.pack_into("<2I", blob, 0x080, *out_st)

    w = list(orig_words)
    w[3] = P.w_mov_imm(1, in_t)
    w[4] = P.w_mov_imm(2, out_t)
    w[9] = P.w_mov_imm(5, new_glp_off)
    w[28] = P.w_mov_imm(6, n_el)
    return w, bytes(blob)


def patch_qk_M(
    orig_words: Sequence[int],
    orig_ph: bytes,
    old_start: int,
    new_start: int,
    q_temp: int,
    k_temp: int,
    s_temp: int,
    new_glp_off: int,
    M: int,
    q_kv_stride: int | None = None,
    abg: int = 4,
) -> tuple[List[int], bytes]:
    """Patch QK (450w) to M=64 (B=8) or M=128 (B=16/chunk) with arbitrary q_kv_stride!"""
    assert len(orig_words) == 450 and M in (64, 128)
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
    qs = q_kv_stride if q_kv_stride is not None else (M * 256)
    w[58] = P.w_muli(15, 4, qs, P.TY_U32)
    w[243] = P.w_muli(16, 4, qs, P.TY_U32)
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


def emit_transpose_c_to_b_W(
    out: List[int], append_ph, tmpl_n04: Sequence[int], ph_n04: bytes,
    C: int, W_conv: int, in_cw: int, out_wc: int, tile_h: int = 256, dtype: int = 0x08,
) -> int:
    assert C % tile_h == 0
    n_tiles = C // tile_h
    for t in range(n_tiles):
        g_tr = append_ph(b""); g_pass = g_tr + 240
        w, bt, bp = B16.make_transpose_tile(
            tmpl_n04, ph_n04, tile_h, W_conv,
            in_cw + t * tile_h * W_conv * 2,
            out_wc + t * tile_h * 2,
            g_tr, g_pass,
            out_stride_w_elems=C,
            dtype=dtype,
        )
        append_ph(bt); append_ph(bp)
        out.extend(w)
    return n_tiles


def emit_transpose_b_to_c_W(
    out: List[int], append_ph, tmpl_n04: Sequence[int], ph_n04: bytes,
    C: int, W_conv: int, in_wc: int, out_cw: int, tile_w: int = 256, dtype: int = 0x08,
) -> int:
    assert C % tile_w == 0
    n_tiles = C // tile_w
    for t in range(n_tiles):
        g_tr = append_ph(b""); g_pass = g_tr + 240
        w, bt, bp = B16.make_transpose_tile(
            tmpl_n04, ph_n04, W_conv, tile_w,
            in_wc + t * tile_w * 2,
            out_cw + t * tile_w * W_conv * 2,
            g_tr, g_pass,
            in_stride_w_elems=C,
            dtype=dtype,
        )
        append_ph(bt); append_ph(bp)
        out.extend(w)
    return n_tiles


# ============================================================================
# Shared Batched Attention/Vector Loops (Parameterized for B=8 & B=32!)
# ============================================================================

def _emit_rmsnorm_loop(
    out: List[int], append_ph, rms_words: Sequence[int], old_start: int, orig_ph: bytes,
    in_row_base: int, out_row_base: int, n_tok: int,
) -> None:
    assert len(rms_words) == 299
    old_glp = (rms_words[6] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 528])
    struct.pack_into("<2I", blob, 0x000, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x030, 0xC000C00A, 0x00000000)
    struct.pack_into("<2I", blob, 0x1E0, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x1F0, 0xC000C00A, 0x00000000)
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 3072, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_row_base, P.TY_U32));  la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_row_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    out.extend(la.finish())

    w = list(rms_words)
    w[6] = P.w_mov_imm(2, new_glp)
    assert (w[51] & 0x7F) == 0x02 and (w[244] & 0x7F) == 0x02
    w[51] = P.w_mov_raml2reg(3, B16.XR_T0)
    w[52] = P.w_mov_imm(4, 0x01000600)
    w[53] = P.w_mov_imm(5, 0x00000100)
    w[244] = P.w_mov_raml2reg(6, B16.XR_T1)
    w[263] = P.w_mov_imm(9, 0x01000600)
    w[264] = P.w_mov_imm(10, 0x00000100)
    out.extend(P.relocate_slice(w, old_start, len(out)))

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, n_tok, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_scale_loop(out: List[int], sc_words: Sequence[int], in_base: int, out_base: int, count: int) -> None:
    assert len(sc_words) == 88
    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())
    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 32768, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32));  la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    out.extend(la.finish())
    w = list(sc_words)
    w[5] = P.w_mov_raml2reg(1, B16.XR_T0)
    w[6] = P.w_mov_raml2reg(2, B16.XR_T1)
    out.extend(w)
    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, count, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_maskadd_loop(
    out: List[int], append_ph, ma_words: Sequence[int], orig_ph: bytes,
    in_base: int, out_base: int, hmask_temp: int, tmask_base: int,
    count: int, kv1_hi: int,
) -> None:
    assert len(ma_words) == 124
    old_glp = (ma_words[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 640])
    for off in (0x030, 0x260):
        lo, hi = struct.unpack_from("<2I", blob, off)
        assert lo == 0x00008008 and hi == 0x00000004
        struct.pack_into("<2I", blob, off, 0x00008008, kv1_hi)
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())
    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 16384, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32));  la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    la.emit(P.w_mov_raml2reg(23, B16.XR_P))
    la.emit(P.w_mov_raml2reg(24, B16.XR_LAST_P))
    la.emit(P.w_mov_imm(25, hmask_temp))
    la.emit(P.w_cmp(23, 24, P.CMP_NE, P.TY_U32))
    la.jc("ma_rdy")
    la.emit(P.w_muli(25, 20, 2048, P.TY_U32))
    la.emit(P.w_addi(25, 25, tmask_base, P.TY_U32))
    la.label("ma_rdy")
    la.emit(P.w_mov_reg2raml(B16.XR_M_CUR_BASE, 25))
    out.extend(la.finish())

    w = list(ma_words)
    w[5] = P.w_mov_raml2reg(1, B16.XR_T0)
    w[6] = P.w_mov_raml2reg(2, B16.XR_M_CUR_BASE)
    w[7] = P.w_mov_raml2reg(3, B16.XR_T1)
    w[10] = P.w_mov_imm(6, new_glp)
    out.extend(w)

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, count, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_softmax_loop(
    out: List[int], sm_words: Sequence[int], in_base: int, out_base: int,
    count: int, xr_mp_base: int, xr_lp_base: int,
) -> None:
    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())
    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 32768, P.TY_U32))
    la.emit(P.w_addi(22, 21, in_base, P.TY_U32));  la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, out_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    la.emit(P.w_muli(21, 20, 64, P.TY_U32))
    la.emit(P.w_addi(22, 21, xr_mp_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_MP_PTR, 22))
    la.emit(P.w_addi(22, 21, xr_lp_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_LP_PTR, 22))
    out.extend(la.finish())
    out.extend(B16.build_instrumented_softmax_b16(sm_words, len(out)))
    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, count, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_merge_loop(
    out: List[int], merge_glp_off: int,
    op_base: int, oacc_base: int,
    count: int, kv_half: int, kv_pad: int,
    xr_mp_base: int, xr_lp_base: int, xr_macc_base: int, xr_lacc_base: int,
) -> None:
    """Parameterized Online-Softmax Merge loop supporting BOTH:
      - verify_b8 (count=8, kv_half=4, kv_pad=16384 -> kv0=0..16K, kv1=32K..48K)
      - prefill_b32 chunk c (count=16, kv_half=8, kv_pad=32768, op_base=OP+c*32K -> kv0=c*32K, kv1=64K+c*32K)
    Fast-path: skips entire loop on active_pages == 1 (abg = 4*count == 0 mod 8!).
    """
    skip_idx = len(out)
    out.extend([
        P.w_mov_raml2reg(20, B16.XR_CTRL),
        P.w_cmpi(20, 1, P.CMP_EQ, P.TY_U32),
        P.w_nop(),
    ])
    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())

    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 4096, P.TY_U32))
    if kv_pad != 0:
        la.emit(P.w_cmpi(20, kv_half, P.CMP_LT, P.TY_U32))
        la.jc("m_nopad")
        la.emit(P.w_addi(21, 21, kv_pad, P.TY_U32))
        la.label("m_nopad")
    la.emit(P.w_addi(22, 21, op_base, P.TY_U32));   la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, oacc_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    la.emit(P.w_muli(21, 20, 64, P.TY_U32))
    la.emit(P.w_addi(22, 21, xr_mp_base, P.TY_U32));   la.emit(P.w_mov_reg2raml(B16.XR_MP_PTR, 22))
    la.emit(P.w_addi(22, 21, xr_lp_base, P.TY_U32));   la.emit(P.w_mov_reg2raml(B16.XR_LP_PTR, 22))
    la.emit(P.w_addi(22, 21, xr_macc_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_MACC_PTR, 22))
    la.emit(P.w_addi(22, 21, xr_lacc_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_LACC_PTR, 22))
    out.extend(la.finish())

    out.extend(B16.build_merge_node_b16(len(out), merge_glp_off))

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, count, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())

    out[skip_idx + 2] = P.w_jc(len(out) * P.WORD)


def _emit_l23_post_loop(
    out: List[int], append_ph, post_words_138: Sequence[int], orig_ph: bytes,
    in0_row_base: int, in1_row_base: int, n_tok: int,
) -> None:
    assert len(post_words_138) == 138
    old_glp = (post_words_138[10] >> 31) & 0xFFFFFFFF
    blob = bytearray(orig_ph[old_glp : old_glp + 432])
    struct.pack_into("<2I", blob, 0x00, 0x01000600, 0x00000100)
    struct.pack_into("<2I", blob, 0x30, 0xC000C00A, 0x00000000)
    new_glp = append_ph(bytes(blob))

    init = P.AsmBuilder(len(out))
    init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    out.extend(init.finish())
    ls = len(out)
    la = P.AsmBuilder(ls)
    la.emit(P.w_mov_raml2reg(20, B16.XR_B))
    la.emit(P.w_muli(21, 20, 3072, P.TY_U32))
    la.emit(P.w_addi(22, 21, in0_row_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
    la.emit(P.w_addi(22, 21, in1_row_base, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
    la.emit(P.w_muli(22, 20, 24576, P.TY_U32));        la.emit(P.w_mov_reg2raml(B16.XR_T2, 22))
    out.extend(la.finish())

    w = list(post_words_138)
    w[10] = P.w_mov_imm(5, new_glp)
    w[42] = P.w_mov_raml2reg(4, B16.XR_T0)
    w[43] = P.w_mov_raml2reg(5, B16.XR_T1)
    a_spr = P.AsmBuilder(len(out) + 84)
    a_spr.emit(P.w_mov_raml2reg(20, B16.XR_T2))
    a_spr.emit_add64_spr15_19(B16.XR_OUT2_LO, B16.XR_OUT2_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="l23_out2")
    out.extend(w[:84] + a_spr.finish() + w[88:])

    lt = P.AsmBuilder(len(out))
    lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
    lt.emit(P.w_cmpi(20, n_tok, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
    out.extend(lt.finish())


def _emit_upfront_inputs_s8(
    out: List[int], append_ph, W24: Sequence[int], s1_24: Sequence[int], ph24: bytes,
    n04_tmpl: Sequence[int], ph_n04: bytes,
    B_active: int, W_conv: int,
    t_h_row: int, t_h_w: int, t_rope_b: int, t_tmask_b: int, t_hmask: int,
    t_k_s8: int, t_v_s8: int,
) -> int:
    """Upfront inputs for verify_b8 (B_active=8, W_conv=16) or prefill_b32 (B_active=32, W_conv=32).
    Returns total abg consumed (guaranteed 0 mod 8!).
    """
    a = P.AsmBuilder(len(out))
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
        a.emit(P.w_mov_raml2reg(4, src_xr))
        a.emit(P.w_mov_reg2raml(dst_xr, 4))
    out.extend(a.finish())

    def _emit_90w_loop(node_k: int, xr_lo: int, xr_hi: int, in_step: int, out_base: int, out_step: int, glp_override: bytes | None = None):
        ws = list(W24[s1_24[node_k]:s1_24[node_k + 1]])
        assert len(ws) == 90
        if glp_override is not None:
            ws[9] = P.w_mov_imm(5, append_ph(glp_override))
        init = P.AsmBuilder(len(out))
        init.emit(P.w_mov_imm(20, 0)); init.emit(P.w_mov_reg2raml(B16.XR_B, 20))
        out.extend(init.finish())
        ls = len(out)
        la = P.AsmBuilder(ls)
        la.emit(P.w_mov_raml2reg(20, B16.XR_B))
        la.emit(P.w_muli(21, 20, in_step, P.TY_U32)); la.emit(P.w_mov_reg2raml(B16.XR_T0, 21))
        la.emit(P.w_muli(22, 20, out_step, P.TY_U32)); la.emit(P.w_addi(22, 22, out_base, P.TY_U32))
        la.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
        out.extend(la.finish())
        w = list(ws)
        w[7] = P.w_mov_raml2reg(3, B16.XR_T1)
        a_spr = P.AsmBuilder(len(out) + 50)
        a_spr.emit(P.w_mov_raml2reg(5, B16.XR_T0))
        a_spr.emit_add64_spr15_19(xr_lo, xr_hi, x_off=5, x_lo=4, x_hi=6, x_base=7, tag=f"in_n{node_k}")
        out.extend(w[:50] + a_spr.finish() + w[54:])
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
        lt.emit(P.w_cmpi(20, B_active, P.CMP_LT, P.TY_U32)); lt.emit(P.w_jc(ls * P.WORD))
        out.extend(lt.finish())

    n00_g = (W24[s1_24[0] + 9] >> 31) & 0xFFFFFFFF
    g00 = bytearray(ph24[n00_g : n00_g + 240])
    struct.pack_into("<2I", g00, 0xC8, 0x01000600, 0x00000100)
    struct.pack_into("<2I", g00, 0xD8, 0xC000C008, 0x00000000)
    _emit_90w_loop(0, B16.XR_IN0_LO, B16.XR_IN0_HI, 24576, t_h_row, 3072, glp_override=bytes(g00))
    n_tr = emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n04, 1536, W_conv, t_h_row, t_h_w, tile_w=256, dtype=0x08)
    _emit_90w_loop(13, B16.XR_IN2_LO, B16.XR_IN2_HI, 65536, t_rope_b, 16384)
    _emit_90w_loop(12, B16.XR_IN1_LO, B16.XR_IN1_HI, 4096, t_tmask_b, 2048)

    w12 = list(W24[s1_24[12]:s1_24[13]])
    w12[7] = P.w_mov_imm(3, t_hmask)
    a12 = P.AsmBuilder(len(out) + 50)
    a12.emit(P.w_mov_raml2reg(4, B16.XR_K_LO)); a12.emit(P.w_mov_reg2spr(15, 4))
    a12.emit(P.w_mov_raml2reg(4, B16.XR_K_HI)); a12.emit(P.w_mov_reg2spr(19, 4))
    a12.emit(P.w_mov_imm(20, B16.XR_CTRL)); a12.emit(P.w_mov_imm(21, 0)); a12.emit(P.w_mov_imm(22, 288))
    a12.emit(P.w_ldxr(P.BASE_INOUT, 20, 21, 22))
    a12.emit(P.w_enew(7)); a12.emit(P.w_eset(P.PIPE_XR, 7)); a12.emit(P.w_ewait(P.PIPE_S, 7))
    a12.emit(P.w_mov_raml2reg(20, B16.XR_CTRL))
    a12.emit(P.w_subi(20, 20, 1, P.TY_U32))
    a12.emit(P.w_mov_reg2raml(B16.XR_LAST_P, 20))
    a12.emit(P.w_mov_raml2reg(20, B16.XR_TAIL_LEN))
    a12.emit(P.w_muli(20, 20, 128, P.TY_U32))
    a12.emit(P.w_addi(21, 20, t_k_s8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(B16.XR_TAIL_K_OFF, 21))
    a12.emit(P.w_addi(21, 20, t_v_s8, P.TY_U32)); a12.emit(P.w_mov_reg2raml(B16.XR_TAIL_V_OFF, 21))
    a12.emit(P.w_mov_imm(1, 4096))
    # n_tr = 6 -> bump hmask abg to 2 so 3*B_active + 6 + 2 == 0 mod 8!
    out.extend(_bump_abg(w12[:50] + a12.finish() + w12[59:], 2))
    total = 3 * B_active + n_tr + 2
    assert total % 8 == 0, f"Upfront abg {total} not 0 mod 8!"
    return total


# ============================================================================
# Model 2 & Model 3: Unified Batched Native-S8 Compiler (`B=8` & `B=32`)!
# ============================================================================

def compile_batched_s8(
    mode: str,
    donor_om: Path | str = N24.DONOR_N24_OM,
    output_om: Path | str | None = None,
) -> Path:
    """Compile either:
      - mode="verify_b8":   W_CONV=16, B_ACTIVE=8, QK M=64, PV M=64x1, TEMP=7.0 MiB
      - mode="prefill_b32": W_CONV=32, B_ACTIVE=32, 2-chunk QK M=128 / PV M=64x2, TEMP=8.0 MiB
    """
    assert mode in ("verify_b8", "prefill_b32")
    if mode == "verify_b8":
        W_CONV, B_ACT = 16, 8
        T_ROPE_B   = 0x010000  # 128 KiB (8 * 16384)
        T_TMASK_B  = 0x030000  #  16 KiB (8 * 2048)
        T_HMASK    = 0x038000  #   4 KiB
        T_H_W      = 0x100000  #  48 KiB
        T_H_W_F    = 0x110000  #  48 KiB
        T_H_ROW    = 0x120000  #  48 KiB
        T_N_ROW    = 0x130000  #  48 KiB
        T_N_W      = 0x140000  #  48 KiB
        T_X_W      = 0x150000  #  48 KiB
        T_Q_W      = 0x160000  #  64 KiB
        T_Q_KV     = 0x170000  #  64 KiB (kv1 @ +32 KiB)
        T_Q_BATCH  = 0x180000  #  64 KiB (kv1 @ +32 KiB)
        T_K_W      = 0x190000  #   8 KiB
        T_K_H      = 0x194000  #   8 KiB (kv1 @ +4 KiB)
        T_KROT_H   = 0x198000  #   8 KiB (kv1 @ +4 KiB)
        T_KQ_H     = 0x19C000  #   4 KiB ([2, 8, 128] S16)
        T_V_W      = 0x1A4000  #   8 KiB
        T_V_H      = 0x1A8000  #   8 KiB (kv1 @ +4 KiB)
        T_VQ_H     = 0x1AC000  #   4 KiB ([2, 8, 128] S16)
        T_S_BATCH  = 0x200000  # 256 KiB ([2, 64, 1024] S16)
        T_S1_BATCH = 0x240000  # 256 KiB
        T_S2_BATCH = 0x280000  # 256 KiB
        T_P_BATCH  = 0x2C0000  # 256 KiB
        T_OP_BATCH = 0x300000  #  64 KiB (kv0 @ +0, kv1 @ +32 KiB)
        T_OACC     = 0x310000  #  64 KiB
        T_O_W      = 0x320000  #  64 KiB
        T_Y_W      = 0x330000  #  48 KiB
        T_GATE_W   = 0x340000  # 144 KiB
        T_UP_W     = 0x380000  # 144 KiB
        T_MUL_W    = 0x3C0000  # 144 KiB
        T_K_S8     = 0x500000  # 256 KiB
        T_V_S8     = 0x580000  # 256 KiB
        NEW_TMP    = 0x700000  # 7.0 MiB!
        Q_KV_STR   = 32768
        K_KV_STR   = 4096
        default_out = OUT_DIR / "verify_b8_paged16k_s8.om"
    else:
        W_CONV, B_ACT = 32, 32
        T_ROPE_B   = 0x010000  # 512 KiB (32 * 16384 -> ends 0x090000)
        T_TMASK_B  = 0x090000  #  64 KiB (32 * 2048  -> ends 0x0A0000)
        T_HMASK    = 0x0A0000  #   4 KiB
        T_H_W      = 0x100000  #  96 KiB
        T_H_W_F    = 0x120000  #  96 KiB
        T_H_ROW    = 0x140000  #  96 KiB
        T_N_ROW    = 0x160000  #  96 KiB
        T_N_W      = 0x180000  #  96 KiB
        T_X_W      = 0x1A0000  #  96 KiB
        T_Q_W      = 0x1C0000  # 128 KiB
        T_Q_KV     = 0x1E0000  # 128 KiB (kv1 @ +64 KiB)
        T_Q_BATCH  = 0x200000  # 128 KiB (kv1 @ +64 KiB)
        T_K_W      = 0x220000  #  16 KiB
        T_K_H      = 0x228000  #  16 KiB (kv1 @ +8 KiB)
        T_KROT_H   = 0x230000  #  16 KiB (kv1 @ +8 KiB)
        T_KQ_H     = 0x238000  #  16 KiB ([2, 32, 128] S16)
        T_V_W      = 0x240000  #  16 KiB
        T_V_H      = 0x248000  #  16 KiB (kv1 @ +8 KiB)
        T_VQ_H     = 0x250000  #  16 KiB ([2, 32, 128] S16)
        T_S_BATCH  = 0x280000  # 512 KiB (reused by chunk 0 & chunk 1!)
        T_S1_BATCH = 0x300000  # 512 KiB
        T_S2_BATCH = 0x380000  # 512 KiB
        T_P_BATCH  = 0x400000  # 512 KiB
        T_OP_BATCH = 0x480000  # 128 KiB (kv0 @ +0, kv1 @ +64 KiB)
        T_OACC     = 0x4A0000  # 128 KiB
        T_O_W      = 0x4C0000  # 128 KiB
        T_Y_W      = 0x4E0000  #  96 KiB
        T_GATE_W   = 0x500000  # 288 KiB (ends 0x548000)
        T_UP_W     = 0x580000  # 288 KiB (ends 0x5C8000)
        T_MUL_W    = 0x600000  # 288 KiB (ends 0x648000)
        T_K_S8     = 0x680000  # 256 KiB (ends 0x6C0000)
        T_V_S8     = 0x700000  # 256 KiB (ends 0x740000)
        NEW_TMP    = 0x800000  # 8.0 MiB constant!
        Q_KV_STR   = 65536
        K_KV_STR   = 8192
        default_out = OUT_DIR / "prefill_b32_paged16k_s8.om"

    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    assert len(W) == 122624

    n04_tmpl, ph_n1 = _load_donor_n04()
    new_ph = bytearray(ph)
    assert len(new_ph) % 16 == 0

    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            if len(new_ph) % 16:
                new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
        return off

    merge_glp_off = append_ph(N24._make_merge_glp(ph_n1))
    s8_load_glp_off = append_ph(make_s8_load_1l_glp(n04_tmpl, ph_n1))

    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))
    layers = B16._locate_layer_nodes(W, starts)

    out: List[int] = []
    gmap: Dict[int, int] = {}
    assert starts[0] == 48
    for k in range(starts[0]):
        gmap[k] = k
    out.extend(W[0:starts[0]])
    gmap[starts[0]] = len(out)

    # 1) Upfront input preprocessing (guaranteed 0 mod 8!)
    _emit_upfront_inputs_s8(
        out, append_ph, W, starts, ph, n04_tmpl, ph_n1,
        B_ACT, W_CONV,
        T_H_ROW, T_H_W, T_ROPE_B, T_TMASK_B, T_HMASK, T_K_S8, T_V_S8,
    )

    # Helper to choose conv abg (3..8) so a block's abg hits 0 mod 8 cleanly!
    def _pick_abg(base_without_conv: int, min_abg: int = 3) -> int:
        rem = (-(base_without_conv)) % 8
        if rem < min_abg:
            rem += 8
        assert min_abg <= rem <= 8, f"Cannot align base={base_without_conv} with min={min_abg} -> {rem}"
        return rem

    layer_export_bytes = 2 * B_ACT * 128  # 2,048 B for B=8, 8,192 B for B=32

    # 2) All 24 transformer layers (L00..L23)
    for d in layers:
        L = d["L"]

        # --- STAGE 1: Pre-Attention RMSNorm + Quant + Q/K/V + Transpose + RoPE + KV Quant + Direct S8 Export ---
        st1_abg = 0
        if L == 0:
            s, e = nrange(d["pre_scale"])
            go = append_ph(b"")
            pw, pb = patch_scale83_W(W[s:e], s, ph, T_H_W, T_H_W_F, go, len(out), W_CONV)
            append_ph(pb); out.extend(pw); st1_abg += 1
            rms0_src = T_H_W_F
        else:
            rms0_src = T_H_W

        st1_abg += emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, rms0_src, T_H_ROW, tile_h=256)
        s, e = nrange(d["rms0"])
        _emit_rmsnorm_loop(out, append_ph, W[s:e], s, ph, T_H_ROW, T_N_ROW, B_ACT); st1_abg += 8 * B_ACT
        st1_abg += emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)

        s, e = nrange(d["quant0"])
        go = append_ph(b"")
        qw, qb = patch_quant67_W(W[s:e], ph, T_N_W, T_X_W, go, W_CONV)
        append_ph(qb); out.extend(qw); st1_abg += 1

        # Compute exact remaining Stage-1 abg BEFORE choosing q_proj & k_proj abgs!
        # Remaining Stage-1: k_proj(k_abg) + v_proj(3) + trQ(8) + trK(2) + trV(2) + RoPE(9*B_ACT) + kq(1) + vq(1) + expK(2) + expV(2)
        rem_st1 = 3 + 8 + 2 + 2 + 9 * B_ACT + 1 + 1 + 2 + 2
        # Pick q_abg + k_abg >= 6 (both in [3..8]) to make (st1_abg + rem_st1 + q_abg + k_abg) % 8 == 0!
        need = (-(st1_abg + rem_st1)) % 8
        # need in 0..7 -> add 8 if need < 6 so q_abg + k_abg in [6..13]
        qk_sum = need if need >= 6 else (need + 8)
        q_abg = min(8, qk_sum - 3)
        k_abg = qk_sum - q_abg
        assert 3 <= q_abg <= 8 and 3 <= k_abg <= 8 and (st1_abg + rem_st1 + q_abg + k_abg) % 8 == 0

        for role, dst_t, abg in (("q_proj", T_Q_W, q_abg), ("k_proj", T_K_W, k_abg), ("v_proj", T_V_W, 3)):
            s, e = nrange(d[role])
            go = append_ph(b"")
            cw, cb = patch_conv177_W(W[s:e], ph, T_X_W, dst_t, go, len(out), W_CONV, abg=abg)
            append_ph(cb); out.extend(cw)

        # Transpose Q, K, V per kv-head half
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_Q_W,            T_Q_KV,            tile_h=256)
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_Q_W + Q_KV_STR, T_Q_KV + Q_KV_STR, tile_h=256)
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_K_W,            T_K_H,             tile_h=128)
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_K_W + K_KV_STR, T_K_H + K_KV_STR,  tile_h=128)
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_V_W,            T_V_H,             tile_h=128)
        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 128,  W_CONV, T_V_W + K_KV_STR, T_V_H + K_KV_STR,  tile_h=128)

        # RoPE loop b = 0 .. B_ACT - 1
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
        out.extend(B16.patch_rope329(W[sq:eq], sq, len(out), B16.XR_T0, B16.XR_T4, B16.XR_T1, n_heads=8, head_stride=256))
        out.extend(B16.patch_rope329(W[sq:eq], sq, len(out), B16.XR_T2, B16.XR_T4, B16.XR_T3, n_heads=8, head_stride=256))
        rak = P.AsmBuilder(len(out))
        rak.emit(P.w_mov_raml2reg(20, B16.XR_B))
        rak.emit(P.w_muli(21, 20, 256, P.TY_U32))
        rak.emit(P.w_addi(22, 21, T_K_H, P.TY_U32));    rak.emit(P.w_mov_reg2raml(B16.XR_T0, 22))
        rak.emit(P.w_addi(22, 21, T_KROT_H, P.TY_U32)); rak.emit(P.w_mov_reg2raml(B16.XR_T1, 22))
        out.extend(rak.finish())
        sk, ek = nrange(d["rope_k"])
        out.extend(B16.patch_rope329(W[sk:ek], sk, len(out), B16.XR_T0, B16.XR_T4, B16.XR_T1, n_heads=2, head_stride=K_KV_STR))
        r_lt = P.AsmBuilder(len(out))
        r_lt.emit(P.w_mov_raml2reg(20, B16.XR_B)); r_lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); r_lt.emit(P.w_mov_reg2raml(B16.XR_B, 20))
        r_lt.emit(P.w_cmpi(20, B_ACT, P.CMP_LT, P.TY_U32)); r_lt.emit(P.w_jc(r_ls * P.WORD))
        out.extend(r_lt.finish())

        # K/V quant ([2, B_ACT, 128] S16, reading stride W_CONV rows from T_KROT_H / T_V_H!)
        s, e = nrange(d["k_quant"])
        go = append_ph(b"")
        kw, kb = patch_kv_quant67_B(W[s:e], ph, T_KROT_H, T_KQ_H, go, B_ACT, in_h_stride_rows=W_CONV)
        append_ph(kb); out.extend(kw)
        s, e = nrange(d["v_quant"])
        go = append_ph(b"")
        vw, vb = patch_kv_quant67_B(W[s:e], ph, T_V_H, T_VQ_H, go, B_ACT, in_h_stride_rows=W_CONV)
        append_ph(vb); out.extend(vw)

        # Direct Native-S8 Host Export to out[0]/out[1] + L * (2 * B_ACT * 128) (ZERO k_exp/v_exp/N757/N762!)
        kas, kae = nrange(d["k_app"])
        vas, vae = nrange(d["v_app"])
        go = append_ph(b"")
        ew, eb = build_s8_export_node(W[kas:kae], ph, B_ACT, T_KQ_H, B16.XR_OUT0_LO, B16.XR_OUT0_HI, L * layer_export_bytes, go, len(out), f"keL{L}", abg=2)
        append_ph(eb); out.extend(ew)
        go = append_ph(b"")
        ew, eb = build_s8_export_node(W[vas:vae], ph, B_ACT, T_VQ_H, B16.XR_OUT1_LO, B16.XR_OUT1_HI, L * layer_export_bytes, go, len(out), f"veL{L}", abg=2)
        append_ph(eb); out.extend(ew)

        # --- STAGE 2: Native-S8 Batched Paged Causal Attention Loop ---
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
        if L > 0:
            lh.emit(P.w_addi(24, 24, L * LAYER_KV_S8, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(B16.XR_V_OFF, 24))
        lh.emit(P.w_addi(25, 24, K_POOL_HDR_BYTES, P.TY_U32))
        lh.emit(P.w_mov_reg2raml(B16.XR_K_OFF, 25))
        out.extend(lh.finish())

        # 2.1 Raw S8 1-layer K & V loads + tail-only S8 scatter (ONCE per page for all B_ACT tokens!)
        #     verify_b8:   abg = 4 + 6 + 2 + 2 = 14 -> + (4 QK + 8 sc + 32 ma + 8 sm + 6 pv = 58) = 72 == 0 mod 8! (+32 merge = 104 == 0 mod 8!)
        #     prefill_b32: abg = 4 + 8 + 2 + 2 = 16 == 0 mod 8! Each chunk = 112 (or 176 w/ merge) == 0 mod 8!
        v_load_abg = 6 if mode == "verify_b8" else 8
        out.extend(build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), B16.XR_K_LO, B16.XR_K_HI, B16.XR_K_OFF, T_K_S8, f"skL{L}", abg=4))
        out.extend(build_s8_load_1l_node(n04_tmpl, s8_load_glp_off, len(out), B16.XR_V_LO, B16.XR_V_HI, B16.XR_V_OFF, T_V_S8, f"svL{L}", abg=v_load_abg))

        go = append_ph(b"")
        ksw, ksb = build_s8_scatter_node(W[kas:kae], ph, B_ACT, T_KQ_H, B16.XR_TAIL_K_OFF, True, B16.XR_P, B16.XR_LAST_P, go, len(out))
        append_ph(ksb); out.extend(ksw)
        go = append_ph(b"")
        vsw, vsb = build_s8_scatter_node(W[vas:vae], ph, B_ACT, T_VQ_H, B16.XR_TAIL_V_OFF, True, B16.XR_P, B16.XR_LAST_P, go, len(out))
        append_ph(vsb); out.extend(vsw)

        if mode == "verify_b8":
            # Single-chunk B=8 Attention: QK M=64, Scale/MaskAdd/Softmax x 8, PV M=64 x 1, Merge x 8!
            s, e = nrange(d["qk"])
            go = append_ph(b"")
            qkw, qkb = patch_qk_M(W[s:e], ph, s, len(out), T_Q_BATCH, T_K_S8, T_S_BATCH, go, M=64, q_kv_stride=Q_KV_STR, abg=4)
            append_ph(qkb); out.extend(qkw)

            s, e = nrange(d["scale"]);   _emit_scale_loop(out, W[s:e], T_S_BATCH, T_S1_BATCH, count=8)
            s, e = nrange(d["maskadd"]); _emit_maskadd_loop(out, append_ph, W[s:e], ph, T_S1_BATCH, T_S2_BATCH, T_HMASK, T_TMASK_B, count=8, kv1_hi=0x20)
            s, e = nrange(d["softmax"]); _emit_softmax_loop(out, W[s:e], T_S2_BATCH, T_P_BATCH, count=8, xr_mp_base=B16.XR_MP, xr_lp_base=B16.XR_LP)

            # PV M=64 x 1! p_kv_stride=128 KiB, o_kv_stride=32 KiB (so kv1 lands at T_OP_BATCH + 32 KiB!)
            s, e = nrange(d["pv"])
            go = append_ph(b"")
            pvw, pvb = B16.patch_pv_M64(W[s:e], ph, s, len(out), T_P_BATCH, T_V_S8, T_OP_BATCH, go, p_kv_stride=131072, o_kv_stride=32768)
            append_ph(pvb); out.extend(pvw)

            _emit_merge_loop(
                out, merge_glp_off, T_OP_BATCH, T_OACC,
                count=8, kv_half=4, kv_pad=16384,
                xr_mp_base=B16.XR_MP, xr_lp_base=B16.XR_LP, xr_macc_base=B16.XR_MACC, xr_lacc_base=B16.XR_LACC,
            )
        else:
            # 2-chunk B=32 Attention sharing the SAME S8 KV page load & SAME 512 KiB S/S1/S2/P scratch!
            # XRAM layout for B=32 (all <= 0x2A00, verified safe!):
            #   0x1200..0x1600: MACC_C0 (256 u32) | 0x1600..0x1A00: LACC_C0 (256 u32)
            #   0x1A00..0x1E00: MACC_C1 (256 u32) | 0x1E00..0x2200: LACC_C1 (256 u32)
            #   0x2200..0x2600: MP_TMP  (256 u32) | 0x2600..0x2A00: LP_TMP  (256 u32)
            XR_MACC_C = (0x1200, 0x1A00)
            XR_LACC_C = (0x1600, 0x1E00)
            XR_MP_TMP = 0x2200
            XR_LP_TMP = 0x2600

            sqk, eqk = nrange(d["qk"])
            ssc, esc = nrange(d["scale"])
            sma, ema = nrange(d["maskadd"])
            ssm, esm = nrange(d["softmax"])
            spv, epv = nrange(d["pv"])

            go_qk = append_ph(b"")
            _, qkb = patch_qk_M(W[sqk:eqk], ph, sqk, 0, T_Q_BATCH, T_K_S8, T_S_BATCH, go_qk, M=128, q_kv_stride=Q_KV_STR, abg=4)
            append_ph(qkb)
            go_pv = append_ph(b"")
            _, pvb = B16.patch_pv_M64(W[spv:epv], ph, spv, 0, T_P_BATCH, T_V_S8, T_OP_BATCH, go_pv, p_kv_stride=262144, o_kv_stride=65536)
            append_ph(pvb)

            for c in (0, 1):
                q_off = T_Q_BATCH + c * 32768
                tm_off = T_TMASK_B + c * 32768
                op_off = T_OP_BATCH + c * 32768
                oa_off = T_OACC + c * 32768

                qkw, _ = patch_qk_M(W[sqk:eqk], ph, sqk, len(out), q_off, T_K_S8, T_S_BATCH, go_qk, M=128, q_kv_stride=Q_KV_STR, abg=4)
                out.extend(qkw)
                _emit_scale_loop(out, W[ssc:esc], T_S_BATCH, T_S1_BATCH, count=16)
                _emit_maskadd_loop(out, append_ph, W[sma:ema], ph, T_S1_BATCH, T_S2_BATCH, T_HMASK, tm_off, count=16, kv1_hi=0x40)
                _emit_softmax_loop(out, W[ssm:esm], T_S2_BATCH, T_P_BATCH, count=16, xr_mp_base=XR_MP_TMP, xr_lp_base=XR_LP_TMP)

                pvw0, _ = B16.patch_pv_M64(W[spv:epv], ph, spv, len(out), T_P_BATCH,          T_V_S8, op_off,         go_pv, p_kv_stride=262144, o_kv_stride=65536)
                out.extend(pvw0)
                pvw1, _ = B16.patch_pv_M64(W[spv:epv], ph, spv, len(out), T_P_BATCH + 131072, T_V_S8, op_off + 16384, go_pv, p_kv_stride=262144, o_kv_stride=65536)
                out.extend(pvw1)

                _emit_merge_loop(
                    out, merge_glp_off, op_off, oa_off,
                    count=16, kv_half=8, kv_pad=32768,
                    xr_mp_base=XR_MP_TMP, xr_lp_base=XR_LP_TMP, xr_macc_base=XR_MACC_C[c], xr_lacc_base=XR_LACC_C[c],
                )

        # Page loop tail
        lt = P.AsmBuilder(len(out))
        lt.emit(P.w_mov_raml2reg(20, B16.XR_P)); lt.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt.emit(P.w_mov_reg2raml(B16.XR_P, 20))
        lt.emit(P.w_mov_raml2reg(21, B16.XR_CTRL)); lt.emit(P.w_cmp(20, 21, P.CMP_LT, P.TY_U32))
        lt.emit(P.w_jc(loop_head * P.WORD))
        out.extend(lt.finish())

        # --- STAGE 3: Post-Attention Transpose + O_proj + Add + RMSNorm + Full 5-Node MLP ---
        # Track exact Stage-3 abg so every layer exits 0 mod 8!
        # Fixed Stage-3 components (excluding o_proj & down):
        #   trO(8) + add_mid(8) + mid_scale(1 if L==0 else 0) + tr1(6) + rms1(8*B_ACT) + tr2(6) + quant1(1)
        #   + gate(8) + up(3) + mul(4 if W==32 else 2) + (add_end(8) if L<23 else trH(6)+trY(6)+post(8*B_ACT))
        mul_abg = 4 if W_CONV == 32 else 2
        down_min = 4 if W_CONV == 32 else 3
        st3_fixed = 8 + 8 + (1 if L == 0 else 0) + 6 + 8 * B_ACT + 6 + 1 + 8 + 3 + mul_abg + (8 if L < 23 else (12 + 8 * B_ACT))
        need3 = (-st3_fixed) % 8
        od_sum = need3
        while od_sum < 3 + down_min:
            od_sum += 8
        o_abg = min(8, od_sum - down_min)
        d_abg = od_sum - o_abg
        assert 3 <= o_abg <= 8 and down_min <= d_abg <= 8 and (st3_fixed + o_abg + d_abg) % 8 == 0

        emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_OP_BATCH,            T_O_W,            tile_w=256)
        emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1024, W_CONV, T_OP_BATCH + Q_KV_STR, T_O_W + Q_KV_STR, tile_w=256)

        s, e = nrange(d["o_proj"])
        go = append_ph(b"")
        ow, ob = patch_conv177_W(W[s:e], ph, T_O_W, T_Y_W, go, len(out), W_CONV, abg=o_abg)
        append_ph(ob); out.extend(ow)

        s, e = nrange(d["add_mid"])
        go = append_ph(b"")
        aw, ab = patch_add_W(W[s:e], s, ph, T_H_W, T_Y_W, T_H_W, go, len(out), W_CONV)
        append_ph(ab); out.extend(aw)

        if L == 0:
            s, e = nrange(d["mid_scale"])
            go = append_ph(b"")
            pw, pb = patch_scale83_W(W[s:e], s, ph, T_H_W, T_H_W_F, go, len(out), W_CONV)
            append_ph(pb); out.extend(pw)
            rms1_src = T_H_W_F
        else:
            rms1_src = T_H_W

        emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, rms1_src, T_H_ROW, tile_h=256)
        s, e = nrange(d["rms1"])
        _emit_rmsnorm_loop(out, append_ph, W[s:e], s, ph, T_H_ROW, T_N_ROW, B_ACT)
        emit_transpose_b_to_c_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_N_ROW, T_N_W, tile_w=256)

        s, e = nrange(d["quant1"])
        go = append_ph(b"")
        qw, qb = patch_quant67_W(W[s:e], ph, T_N_W, T_X_W, go, W_CONV)
        append_ph(qb); out.extend(qw)

        sg, eg = nrange(d["gate"])
        ss, es = nrange(d["silu"])
        g_off = append_ph(b""); s_off = g_off + 608
        gw, sw, gb, sb = patch_gate157_silu70_W(W[sg:eg], W[ss:es], ph, T_X_W, T_GATE_W, g_off, s_off, len(out), W_CONV)
        append_ph(gb); append_ph(sb); out.extend(gw); out.extend(sw)

        s, e = nrange(d["up"])
        go = append_ph(b"")
        uw, ub = patch_conv177_W(W[s:e], ph, T_X_W, T_UP_W, go, len(out), W_CONV, abg=3)
        append_ph(ub); out.extend(uw)

        s, e = nrange(d["mul"])
        go = append_ph(b"")
        mw, mb = patch_mul101_W(W[s:e], ph, T_GATE_W, T_UP_W, T_MUL_W, go, W_CONV)
        append_ph(mb); out.extend(mw)

        s, e = nrange(d["down"])
        go = append_ph(b"")
        dw, db = patch_conv177_W(W[s:e], ph, T_MUL_W, T_Y_W, go, len(out), W_CONV, abg=d_abg, is_down_w32=(W_CONV == 32))
        append_ph(db); out.extend(dw)

        if L < 23:
            s, e = nrange(d["add_end"])
            go = append_ph(b"")
            aw, ab = patch_add_W(W[s:e], s, ph, T_H_W, T_Y_W, T_H_W, go, len(out), W_CONV)
            append_ph(ab); out.extend(aw)
        else:
            emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_H_W, T_H_ROW, tile_h=256)
            emit_transpose_c_to_b_W(out, append_ph, n04_tmpl, ph_n1, 1536, W_CONV, T_Y_W, T_N_ROW, tile_h=256)
            sp, ep = nrange(d["post"])
            _emit_l23_post_loop(out, append_ph, W[sp : sp + 138], ph, T_H_ROW, T_N_ROW, B_ACT)

            epi_old = sp + 138
            epi_new = len(out)
            for k in range(epi_old, len(W)):
                gmap[k] = epi_new + (k - epi_old)
            out.extend(P.relocate_slice(W[epi_old:len(W)], epi_old, epi_new, global_target_map=gmap))

    out[0:starts[0]] = P.relocate_slice(W[0:starts[0]], 0, 0, global_target_map=gmap)
    if len(out) % 2:
        out.append(P.w_nop())

    om = P.pack_om(bytes(new_ph), out, item, NEW_TMP, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    dest = Path(output_om) if output_om is not None else default_out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(f"[{mode}] Compiled {dest}: {len(W):,}w -> {len(out):,}w, size={len(om):,} B, tmp={NEW_TMP:,} B ({NEW_TMP/(1024*1024):.1f} MiB!)")
    return dest


if __name__ == "__main__":
    compile_decode_paged16k_s8()
    compile_batched_s8("verify_b8")
    compile_batched_s8("prefill_b32")
