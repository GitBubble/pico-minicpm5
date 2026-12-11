#!/usr/bin/env python3
"""Zero-ATC Hardware A16W4-PLUT Pruned-Vocab Draft LM Head Compiler (`head_draft_30k_w4.om`).

Compiles a frequency-pruned `V_draft`-vocab (default `30,720 = 192*160 = 120*256 = 30*1024`)
A16W4-PLUT Batch-4 Parallel Draft LM Head directly from silicon-proven `head_flat.om` — ZERO ATC!

Why `V_draft = 30,720` (4.25x smaller than full 130,560 vocab)?
  - Exact simultaneous multiple of Cube `CHUNK_W=160`, transpose `TILE=256`, and `vmax_f16` `BLOCK=1024`!
  - Shrinks W4-PLUT weight payload from `97.6 MiB` (`8.9-9.6 ms`) -> **`23.0 MiB` (`~2.2 ms` NPU!)**
    and shrinks Cortex-A55 Top-K postprocessing by >4x (`~0.5 ms`!) -> unlocks 4-step serial
    1-Layer EAGLE-NPU drafting in `~18-20 ms` while full-130,560 W8 `head_flat_b8.om` keeps
    verification 100% lossless!

Host ABI (rebound via `svp_acl_update_data_buffer`):
  in[0] : hidden_b4    4 x 24,576 B = 98,304 B (up to B=4 FP32 C4 hidden states)
  in[1] : zero_res     24,576 B zeros (standard head_flat residual slot)
  out[0]: packed_out   `B * HDR_ROW_BYTES + 16 * (V_draft * 2)` B (< 1 MiB for V=30,720!):
            [0 .. B*HDR_ROW_BYTES)            : B x (H_BMAX * 32 B) Q8 signed int16 block maxes (`<h30x`, val/256 + 14.297 = logit)
            [B*HDR_ROW_BYTES .. end)          : [16, V_draft] raw S16 logits (scale = 0.106689453125)
"""
from __future__ import annotations

import argparse
import struct
import os
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

try:
    from . import pico_isa as P
    from . import paged_attn_n24 as N24
    from . import paged_prefill_b16_n24 as B16
    from . import head_flat_b8 as HB8
    from . import head_flat_b8_w4 as HB8W4
    from . import pico_a16w4_plut_packer as w4p
except ImportError:
    import pico_isa as P  # type: ignore[no-redef]
    import paged_attn_n24 as N24  # type: ignore[no-redef]
    import paged_prefill_b16_n24 as B16  # type: ignore[no-redef]
    import head_flat_b8 as HB8  # type: ignore[no-redef]
    import head_flat_b8_w4 as HB8W4  # type: ignore[no-redef]
    import pico_a16w4_plut_packer as w4p  # type: ignore[no-redef]

K_HEAD = 1536
CHUNK_W = 160
W_CONV = 16


def _fit_plut_and_codes_general(weights_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit 16-entry signed-int8 Lloyd-Max PLUT + per-col optimal u4 codes & b_scale for arbitrary N."""
    W = weights_i8.astype(np.float32)  # [K=1536, N]
    K, N = W.shape
    col_absmax = np.maximum(np.max(np.abs(W), axis=0), 1.0)
    step = max(1, N // 8192)
    sub = (W[:, ::step] / col_absmax[None, ::step]).ravel()

    qs = np.linspace(0.002, 0.998, 16)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(12):
        mids = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(mids, sub)
        for c in range(16):
            mask = (idx == c)
            if mask.any():
                centers[c] = float(sub[mask].mean())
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

    b_scale = (col_absmax / 127.0).astype(np.float32)
    codes = np.empty_like(weights_i8, dtype=np.uint8)
    stripe = 8192
    for s0 in range(0, N, stripe):
        s1 = min(N, s0 + stripe)
        Ws = W[:, s0:s1]
        bs = b_scale[s0:s1].copy()
        for _ in range(3):
            Wn = Ws / np.maximum(bs[None, :], 1e-6)
            cs = np.searchsorted(mids_base, Wn).astype(np.uint8)
            P_m = plut_f[cs]
            bs = np.maximum(np.sum(Ws * P_m, axis=0) / np.maximum(np.sum(P_m * P_m, axis=0), 1e-6), 1e-4)
        codes[:, s0:s1] = cs
        b_scale[s0:s1] = bs

    W_sub = W[:, ::step]
    P_sub = plut_f[codes[:, ::step]] * b_scale[None, ::step]
    w_cos = float(np.sum(W_sub * P_sub) / (np.linalg.norm(W_sub) * np.linalg.norm(P_sub) + 1e-12))
    print(f"[W4-DraftHead N={N}] PLUT={plut_i8.tolist()}, weight_cos={w_cos:.5f}, b_scale=[{b_scale.min():.4f}, {b_scale.max():.4f}]")
    return plut_i8, codes, b_scale, w_cos


def _make_bmax_glp_pruned(n06_glp: bytes, merge_glp: bytes, v_draft: int, h_bmax: int) -> bytes:
    """Build 432 B GLP for pruned-vocab on-NPU block-max:
      - dld: `[C=1, H=1, W=v_draft]` S16 -> FP16 with exact N06 scale `0xcb262ed4`
      - dst: `[C=1, H=h_bmax, W=16]` FP16 (`h_bmax * 32` B contiguous)
      - v  : `h_bmax * 16` FP16 elements, scale=1.0
    """
    assert v_draft % 1024 == 0 and h_bmax >= (v_draft // 1024)
    blob = bytearray(merge_glp)
    assert len(blob) == 432
    blob[0x000:0x070] = n06_glp[0x000:0x070]

    # Patch dld input shape `[C=1, H=1, W=v_draft]` and exact 16-byte stride encoding (bits[23:8]=ws, bits[47:24]=hs)!
    struct.pack_into("<2I", blob, 0x000, (1 << 24) | v_draft, 0x00000100)
    struct.pack_into("<2I", blob, 0x008, (1 << 24) | v_draft, 0x00000100)
    ws_in = (v_draft * 2) // 16
    hs_in = ws_in  # H = 1 -> hs = 1 * ws
    struct.pack_into("<2I", blob, 0x030, ((hs_in & 0xFF) << 24) | ((ws_in & 0xFFFF) << 8) | 0x08, hs_in >> 8)

    # Patch dst `[C=1, H=h_bmax, W=16]` FP16 (`ws=2` (32B), `hs=h_bmax*2`, dtype=0x0A)!
    assert h_bmax % 2 == 0
    ws_out = 2
    hs_out = h_bmax * ws_out
    struct.pack_into("<2I", blob, 0x070, (h_bmax << 24) | 16, 0x00000100)
    struct.pack_into("<2I", blob, 0x080, ((hs_out & 0xFF) << 24) | ((ws_out & 0xFFFF) << 8) | 0x0A, hs_out >> 8)

    n_el = h_bmax * 16
    struct.pack_into("<2I", blob, 0x0A0, (1 << 24) | n_el, 0x00000100)
    struct.pack_into("<2I", blob, 0x0B8, 0x00003C00, 0x00003C00)
    struct.pack_into("<2I", blob, 0x0C8, 0x0000FFFF, 0x00007FFF)
    return bytes(blob)


def _build_blockmax_node_pruned(new_start: int, bmax_glp_off: int, n_blocks: int, h_bmax: int) -> List[int]:
    """Emit self-contained abg=4 block-max node for `n_blocks` full 1024-token blocks (zero partial tail!)."""
    a = P.AsmBuilder(new_start)
    a.emit(P.w_fset(P.PIPE_S, 30, 1))
    a.emit(P.w_fset(P.PIPE_S, 30, 0))
    a.emit(P.w_actva(0))
    a.emit(P.w_allocbg(4))  # bg[0]=logits (<=128 KiB), bg[1]=maxes (1 KiB), bg[2]=zeros (1 KiB)

    a.emit(P.w_mov_imm(1, 0x5A0))
    a.emit(P.w_mov_imm(2, 432))
    a.emit(P.w_mov_imm(3, bmax_glp_off))
    a.emit(P.w_ldxr(P.BASE_INST, 1, 3, 2))
    for pipe in (P.PIPE_DLD, P.PIPE_DST, P.PIPE_V):
        a.emit(P.w_enew(1))
        a.emit(P.w_eset(P.PIPE_XR, 1))
        a.emit(P.w_ewait(pipe, 1))
    a.emit(P.w_mov_imm(2, 112)); a.emit(P.w_ldgp(P.PIPE_DLD, 0, 2, 0x5A0))
    a.emit(P.w_mov_imm(2, 40));  a.emit(P.w_ldgp(P.PIPE_DST, 0, 2, 0x610))
    a.emit(P.w_mov_imm(2, 280)); a.emit(P.w_ldgp(P.PIPE_V,   0, 2, 0x638))

    # Load `n_blocks * 1024` S16 logits -> FP16 in UB bg[0]
    a.emit(P.w_mov_raml2reg(20, HB8.XR_T0))
    a.emit_add64_spr15_19(HB8.XR_OUT0_LO, HB8.XR_OUT0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="bmax_in")
    a.emit(P.w_mov_imm(12, 0)); a.emit(P.w_mov_imm(13, 0)); a.emit(P.w_mov_imm(14, 0))
    a.emit(P.w_dld(P.BASE_INOUT, 12, 13, 14, swid=0))
    a.emit(P.w_enew(1)); a.emit(P.w_eset(P.PIPE_DLD, 1)); a.emit(P.w_ewait(P.PIPE_V, 1))

    # Loop blk = 0..n_blocks-1: vmax_f16(1024) -> X9 -> bg[1]+blk*32; bg[2]+blk*32 = 0
    a.emit(P.w_mov_imm(11, 0x80000009))
    a.emit(P.w_mov_imm(15, 0))
    a.emit(P.w_mov_imm(16, 16))
    a.emit(P.w_mov_imm(17, 1024))
    a.emit(P.w_mov_imm(20, 0))
    a.emit(P.w_mov_imm(21, 0))
    a.emit(P.w_mov_imm(22, 0x40000))
    a.emit(P.w_mov_imm(23, 0x80000))

    a.label("blk_loop")
    a.emit(P.w_vmax_f16(11, 21, 17, xm_mode=4))
    a.emit(P.w_enew(2)); a.emit(P.w_eset(P.PIPE_V, 2)); a.emit(P.w_ewait(P.PIPE_S, 2))
    a.emit(P.w_vsemad_f16(22, 21, 15, 16, 9))
    a.emit(P.w_vsemad_f16(23, 21, 15, 16, 15))
    a.emit(P.w_bar())
    a.emit(P.w_addi(20, 20, 1, P.TY_U32))
    a.emit(P.w_addi(21, 21, 2048, P.TY_U32))
    a.emit(P.w_addi(22, 22, 32, P.TY_U32))
    a.emit(P.w_addi(23, 23, 32, P.TY_U32))
    a.emit(P.w_cmpi(20, n_blocks, P.CMP_LT, P.TY_U32))
    a.jc("blk_loop")

    # Zero any padding blocks [n_blocks .. h_bmax)
    for pb in range(n_blocks, h_bmax):
        a.emit(P.w_vsemad_f16(22, 15, 15, 16, 15))
        a.emit(P.w_vsemad_f16(23, 15, 15, 16, 15))
        a.emit(P.w_addi(22, 22, 32, P.TY_U32))
        a.emit(P.w_addi(23, 23, 32, P.TY_U32))
    if h_bmax > n_blocks:
        a.emit(P.w_bar())

    # Stream `h_bmax * 16` FP16 elements (`h_bmax * 32` B) to out[0] + XR_T1
    a.emit(P.w_mov_raml2reg(20, HB8.XR_T1))
    a.emit_add64_spr15_19(HB8.XR_OUT0_LO, HB8.XR_OUT0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="bmax_out")
    a.emit(P.w_mov_imm(4, h_bmax * 16))
    a.emit(P.w_mov_imm(10, 0))
    a.emit(P.w_mov_imm(12, 0xA0000000))
    a.emit(P.w_mov_imm(13, 0x28040000))
    a.emit(P.w_mov_imm(15, 0x28080000))
    a.emit(P.w_vvasltc(12, 13, 15, 4, mask_en=0))
    a.emit(P.w_dstr(P.BASE_INOUT, 10, src_udt=0))
    a.emit(P.w_enew(1)); a.emit(P.w_eset(P.PIPE_V, 1)); a.emit(P.w_ewait(P.PIPE_UBM, 1))

    for bg in range(4):
        a.emit(P.w_frvbg(P.PIPE_V, bg))
    for pipe in (P.PIPE_XR, P.PIPE_DLD, P.PIPE_DST, P.PIPE_UBM, P.PIPE_V):
        a.emit(P.w_enew(0)); a.emit(P.w_eset(pipe, 0)); a.emit(P.w_ewait(P.PIPE_S, 0))
    a.emit(P.w_fset(P.PIPE_DST, 31, 1))
    a.emit(P.w_fset(P.PIPE_DST, 31, 0))
    return a.finish()


def compile_head_draft_w4(
    draft_vocab_ids: Sequence[int] | np.ndarray,
    output_om: Path | str,
    batch_b: int = 4,
    donor_om: Path | str = HB8.DONOR_HEAD_OM,
) -> dict:
    ids = np.asarray(draft_vocab_ids, dtype=np.int64)
    v_draft = int(len(ids))
    assert v_draft % 5120 == 0 and 5120 <= v_draft <= 130560, (
        f"v_draft={v_draft} must be a multiple of 5120 (lcm(160, 256, 1024))!"
    )
    assert 1 <= batch_b <= 8
    n_chunks = v_draft // CHUNK_W      # 192 for 30,720
    n_tiles = v_draft // 256           # 120 for 30,720
    n_blocks = v_draft // 1024         # 30 for 30,720
    h_bmax = ((n_blocks + 1) // 2) * 2 # even >= n_blocks (30 for 30,720; 16 for 15,360)
    if h_bmax == 30:
        h_bmax = 32  # clean 1,024 B power-of-2 header row per token!
    hdr_row_bytes = h_bmax * 32        # 1,024 B for 30,720; 512 B for 15,360
    bmax_hdr_bytes = batch_b * hdr_row_bytes
    logit_row_bytes = v_draft * 2
    out0_total_bytes = bmax_hdr_bytes + W_CONV * logit_row_bytes
    # TEMP layout: T_Y_C16 at 0x060000 takes v_draft * 32 B (983,040 B for 30,720 -> ends 0x150000 < 0x180000!)
    new_tmp_size = ((HB8.T_Y_C16 + v_draft * W_CONV * 2 + 0xFFFF) // 0x10000) * 0x10000

    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    assert len(starts) == 7
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))

    # 1) Decode donor full-vocab W8 lm_head & slice ONLY the `v_draft` selected rows!
    descs = [w4p.ChunkDescriptor(*struct.unpack_from("<2I", ph, HB8W4.DESC_TABLE_OFF + i * 8)) for i in range(HB8W4.CHUNK_CNT)]
    row = w4p.decode_w8_row(ph, k=K_HEAD, chunk_widths=[CHUNK_W] * HB8W4.CHUNK_CNT, descriptors=descs)
    in_zp = w4p.derive_input_zero_point(row.compensation, row.values)
    assert in_zp == 0

    sub_vals = np.ascontiguousarray(row.values[:, ids])
    sub_req  = np.ascontiguousarray(row.requant_bits[ids])
    sub_tail = np.ascontiguousarray(row.record_tail[ids])

    plut_i8, codes_u8, b_scale, w_cos = _fit_plut_and_codes_general(sub_vals)
    packed = w4p.pack_u4i_row(
        codes=codes_u8,
        plut=plut_i8,
        input_zero_point=in_zp,
        original_requant_bits=sub_req,
        b_scale=b_scale,
        original_scale=np.ones(v_draft, dtype=np.float64),
        record_tail=sub_tail,
        chunk_widths=[CHUNK_W] * n_chunks,
    )
    assert len(packed.payload) == n_chunks * CHUNK_W * (16 + K_HEAD // 2)

    # 2) Compact parameter_head: [packed.payload] + [tail_ph starting at DESC_TABLE_OFF]
    delta = HB8W4.DESC_TABLE_OFF - len(packed.payload)
    assert delta > 0 and delta % 16 == 0
    tail_ph = bytearray(ph[HB8W4.DESC_TABLE_OFF:])
    for i in range(n_chunks):
        struct.pack_into("<2I", tail_ph, i * 8, packed.chunk_offsets[i], packed.chunk_lengths[i])
    comp_ph = bytearray(packed.payload) + tail_ph
    assert len(comp_ph) % 16 == 0

    W_rel = list(W)
    for i, w in enumerate(W_rel):
        if (w & 0x7F) == 0x1C and ((w >> 7) & 7) == 7:
            imm = (w >> 31) & 0xFFFFFFFF
            if HB8W4.DESC_TABLE_OFF <= imm < len(ph):
                W_rel[i] = P.w_mov_imm((w >> 10) & 0x3F, imm - delta)

    _, ph_n1, _, _, wb_n1 = P.writer.decompose(str(N24.DONOR_N1_OM))
    W_n1 = [struct.unpack("<Q", b)[0] for b in wb_n1]
    s_n1 = [i for i, w in enumerate(W_n1) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    n04_tmpl = W_n1[s_n1[4]:s_n1[5]]

    new_ph = bytearray(comp_ph)
    def append_ph(blob: bytes) -> int:
        off = len(new_ph)
        assert off % 16 == 0
        if blob:
            new_ph.extend(blob)
            if len(new_ph) % 16:
                new_ph.extend(b"\x00" * (16 - len(new_ph) % 16))
        return off

    out: List[int] = []
    gmap: Dict[int, int] = {}
    for k in range(starts[0]):
        gmap[k] = k
    out.extend(W_rel[0:starts[0]])
    gmap[starts[0]] = len(out)

    a_sv = P.AsmBuilder(len(out))
    for src, dst in ((0x120, HB8.XR_IN0_LO), (0x124, HB8.XR_IN0_HI), (0x130, HB8.XR_OUT0_LO), (0x134, HB8.XR_OUT0_HI)):
        a_sv.emit(P.w_mov_raml2reg(4, src))
        a_sv.emit(P.w_mov_reg2raml(dst, 4))
    out.extend(a_sv.finish())

    # Compute exact mod-8 N00 abg:
    # rest = 16*B (N01+N02) + 6 (tr_N) + 1 (N03) + 7 (N04) + n_tiles (tr_Y) + 4*B (bmax)
    rest_abg = 16 * batch_b + 6 + 1 + 7 + n_tiles + 4 * batch_b
    abg_n00 = (8 - (rest_abg % 8)) % 8
    if abg_n00 == 0:
        abg_n00 = 8
    assert (abg_n00 + rest_abg) % 8 == 0

    # 1) N00
    s0, e0 = nrange(0)
    out.extend(B16._bump_abg(list(W_rel[s0:e0]), abg_n00))

    # 2) Loop b=0..B-1: N01 + N02 RMSNorm
    s1, e1 = nrange(1); s2, e2 = nrange(2)
    w2_base = list(W_rel[s2:e2])
    g2_old = (w2_base[6] >> 31) & 0xFFFFFFFF
    g2_blob = bytearray(comp_ph[g2_old : g2_old + 528])
    struct.pack_into("<2I", g2_blob, 0x1E0, 0x01000600, 0x00000100)
    struct.pack_into("<2I", g2_blob, 0x1F0, 0xC000C00A, 0x00000000)
    g2_new = append_ph(bytes(g2_blob))

    ai = P.AsmBuilder(len(out))
    ai.emit(P.w_mov_imm(20, 0)); ai.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    out.extend(ai.finish())
    ls1 = len(out)
    la1 = P.AsmBuilder(ls1)
    la1.emit(P.w_mov_raml2reg(20, HB8.XR_B))
    la1.emit(P.w_muli(21, 20, 24576, P.TY_U32)); la1.emit(P.w_mov_reg2raml(HB8.XR_T0, 21))
    la1.emit(P.w_muli(22, 20, 3072, P.TY_U32));  la1.emit(P.w_addi(22, 22, HB8.T_N_ROW, P.TY_U32))
    la1.emit(P.w_mov_reg2raml(HB8.XR_T1, 22))
    out.extend(la1.finish())

    w1 = list(W_rel[s1:e1])
    a_spr1 = P.AsmBuilder(len(out) + 60)
    a_spr1.emit(P.w_mov_raml2reg(20, HB8.XR_T0))
    a_spr1.emit_add64_spr15_19(HB8.XR_IN0_LO, HB8.XR_IN0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="h_in0")
    out.extend(w1[:60] + a_spr1.finish() + w1[64:])

    w2 = list(w2_base)
    w2[6] = P.w_mov_imm(2, g2_new)
    w2[244] = P.w_mov_raml2reg(6, HB8.XR_T1)
    w2[263] = P.w_mov_imm(9, 0x01000600)
    w2[264] = P.w_mov_imm(10, 0x00000100)
    out.extend(P.relocate_slice(w2, s2, len(out)))

    lt1 = P.AsmBuilder(len(out))
    lt1.emit(P.w_mov_raml2reg(20, HB8.XR_B)); lt1.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt1.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    lt1.emit(P.w_cmpi(20, batch_b, P.CMP_LT, P.TY_U32)); lt1.emit(P.w_jc(ls1 * P.WORD))
    out.extend(lt1.finish())

    # 3) Transpose [16, 1536] -> [1536, 16]
    B16.emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1536, HB8.T_N_ROW, HB8.T_N_16, tile_w=256, dtype=0x08)

    # 4) N03 Quant W=16
    s3, e3 = nrange(3)
    go3 = append_ph(b"")
    w3, b3 = B16.patch_quant67_W16(W_rel[s3:e3], bytes(comp_ph), HB8.T_N_16, HB8.T_X_16, go3)
    append_ph(b3); out.extend(w3)

    # 5) N04 Pruned LM Head W=16 + Hardware u4i + n_chunks loop bound!
    s4, e4 = nrange(4)
    go4 = append_ph(b"")
    w4, b4 = B16.patch_conv177_W16(W_rel[s4:e4], bytes(comp_ph), HB8.T_X_16, HB8.T_Y_C16, go4, len(out), abg=7)
    # Patch descriptor table byte length (+77) and loop bound (+124: cmpi r21, n_chunks - 1)!
    assert ((w4[77] >> 31) & 0xFFFFFFFF) == 6528
    w4[77] = P.w_mov_imm(14, n_chunks * 8)
    assert w4[124] == P.w_cmpi(21, HB8W4.CHUNK_CNT - 1, P.CMP_NE, P.TY_U32)
    w4[124] = P.w_cmpi(21, n_chunks - 1, P.CMP_NE, P.TY_U32)

    b4_mut = bytearray(b4)
    # Cleanly update GLP nominal output channel count (+070, +0a8, +150)
    for off in (0x070, 0x0A8, 0x150):
        struct.pack_into("<I", b4_mut, off + 4, (v_draft << 8) & 0xFFFFFF00)
    n04_old_glp_orig = (W[s4 + 4] >> 31) & 0xFFFFFFFF
    slot4_rel  = 202_637_560 - n04_old_glp_orig
    slot20_rel = 202_637_688 - n04_old_glp_orig
    slot21_rel = 202_637_696 - n04_old_glp_orig
    slot4_val = struct.unpack_from("<Q", b4_mut, slot4_rel)[0]
    assert ((slot4_val >> 20) & 0xF) == 6
    new_slot4 = (slot4_val & ~(0xF << 20)) | (3 << 20)
    struct.pack_into("<Q", b4_mut, slot4_rel, new_slot4)
    struct.pack_into("<Q", b4_mut, slot20_rel, packed.plut_words[0])
    struct.pack_into("<Q", b4_mut, slot21_rel, packed.plut_words[1])
    append_ph(bytes(b4_mut)); out.extend(w4)

    # 6) n_tiles-tile Transpose [v_draft, 16] -> out[0] + bmax_hdr_bytes [16, v_draft]
    g_tr_y = append_ph(b""); g_pass_y = g_tr_y + 240
    wt_y, bt_y, bp_y = B16.make_transpose_tile(
        n04_tmpl, ph_n1, 256, W_CONV, 0, 0, g_tr_y, g_pass_y,
        out_stride_w_elems=v_draft, dtype=0x08,
    )
    append_ph(bt_y); append_ph(bp_y)
    dstr_i = next(i for i, x in enumerate(wt_y) if (x & 0x7F) == 0x52)
    wt_y[4] = P.w_mov_raml2reg(0, HB8.XR_T0)
    wt_y[5] = P.w_mov_imm(1, 0)
    wt_y[dstr_i] = P.w_parity((wt_y[dstr_i] & ~(7 << 7)) | (P.BASE_INOUT << 7))

    ai_y = P.AsmBuilder(len(out))
    ai_y.emit(P.w_mov_imm(20, 0)); ai_y.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    out.extend(ai_y.finish())
    ls_y = len(out)
    la_y = P.AsmBuilder(ls_y)
    la_y.emit(P.w_mov_raml2reg(20, HB8.XR_B))
    la_y.emit(P.w_muli(21, 20, 256 * W_CONV * 2, P.TY_U32)); la_y.emit(P.w_addi(21, 21, HB8.T_Y_C16, P.TY_U32))
    la_y.emit(P.w_mov_reg2raml(HB8.XR_T0, 21))
    la_y.emit(P.w_muli(22, 20, 256 * 2, P.TY_U32)); la_y.emit(P.w_addi(22, 22, bmax_hdr_bytes, P.TY_U32))
    la_y.emit(P.w_mov_reg2raml(HB8.XR_T1, 22))
    out.extend(la_y.finish())

    a_spr_y = P.AsmBuilder(len(out) + 6)
    a_spr_y.emit(P.w_mov_raml2reg(20, HB8.XR_T1))
    a_spr_y.emit_add64_spr15_19(HB8.XR_OUT0_LO, HB8.XR_OUT0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="hy_out")
    out.extend(wt_y[:6] + a_spr_y.finish() + wt_y[6:])

    lt_y = P.AsmBuilder(len(out))
    lt_y.emit(P.w_mov_raml2reg(20, HB8.XR_B)); lt_y.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt_y.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    lt_y.emit(P.w_cmpi(20, n_tiles, P.CMP_LT, P.TY_U32)); lt_y.emit(P.w_jc(ls_y * P.WORD))
    out.extend(lt_y.finish())

    # 7) B-Token On-NPU Calibrated FP16 Block-Max Loop (`n_blocks` full 1024-token blocks!)
    s6, e6 = nrange(6)
    g6_old = (W_rel[s6 + 3] >> 31) & 0xFFFFFFFF
    bmax_glp_off = append_ph(
        _make_bmax_glp_pruned(bytes(comp_ph[g6_old : g6_old + 528]), N24._make_merge_glp(ph_n1), v_draft, h_bmax)
    )

    ai_bm = P.AsmBuilder(len(out))
    ai_bm.emit(P.w_mov_imm(20, 0)); ai_bm.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    out.extend(ai_bm.finish())
    ls_bm = len(out)
    la_bm = P.AsmBuilder(ls_bm)
    la_bm.emit(P.w_mov_raml2reg(20, HB8.XR_B))
    la_bm.emit(P.w_muli(21, 20, logit_row_bytes, P.TY_U32)); la_bm.emit(P.w_addi(21, 21, bmax_hdr_bytes, P.TY_U32))
    la_bm.emit(P.w_mov_reg2raml(HB8.XR_T0, 21))
    la_bm.emit(P.w_muli(22, 20, hdr_row_bytes, P.TY_U32)); la_bm.emit(P.w_mov_reg2raml(HB8.XR_T1, 22))
    out.extend(la_bm.finish())
    out.extend(_build_blockmax_node_pruned(len(out), bmax_glp_off, n_blocks, h_bmax))
    lt_bm = P.AsmBuilder(len(out))
    lt_bm.emit(P.w_mov_raml2reg(20, HB8.XR_B)); lt_bm.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt_bm.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    lt_bm.emit(P.w_cmpi(20, batch_b, P.CMP_LT, P.TY_U32)); lt_bm.emit(P.w_jc(ls_bm * P.WORD))
    out.extend(lt_bm.finish())

    # 8) Epilogue
    epi_old = s6 + 91
    epi_new = len(out)
    for k in range(epi_old, len(W_rel)):
        gmap[k] = epi_new + (k - epi_old)
    out.extend(P.relocate_slice(W_rel[epi_old:], epi_old, epi_new, global_target_map=gmap))
    out[0:starts[0]] = P.relocate_slice(W_rel[0:starts[0]], 0, 0, global_target_map=gmap)
    if len(out) % 2:
        out.append(P.w_nop())

    om = P.pack_om(bytes(new_ph), out, item, new_tmp_size, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    dest = Path(output_om)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    meta = {
        "output_om": str(dest),
        "v_draft": v_draft,
        "batch_b": batch_b,
        "n_chunks": n_chunks,
        "n_tiles": n_tiles,
        "n_blocks": n_blocks,
        "h_bmax": h_bmax,
        "hdr_row_bytes": hdr_row_bytes,
        "bmax_hdr_bytes": bmax_hdr_bytes,
        "logit_row_bytes": logit_row_bytes,
        "out0_total_bytes": out0_total_bytes,
        "tmp_bytes": new_tmp_size,
        "om_bytes": len(om),
        "weight_cos": round(w_cos, 6),
    }
    print(
        f"[W4-DraftHead] Compiled {dest}: {len(out)}w, V={v_draft}, B={batch_b}, "
        f"size={len(om)/(1024*1024):.2f} MiB, tmp={new_tmp_size:,} B, out0={out0_total_bytes:,} B"
    )
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-npy", type=str, default=None)
    ap.add_argument("--v-draft", type=int, default=30720)
    ap.add_argument("--batch-b", type=int, default=4)
    ap.add_argument(
        "--out",
        type=str,
        default=str(Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged")) / "head_draft_30k_w4.om"),
    )
    args = ap.parse_args()
    ids = np.load(args.vocab_npy) if args.vocab_npy else np.arange(args.v_draft, dtype=np.int32)
    compile_head_draft_w4(ids, output_om=args.out, batch_b=args.batch_b)
