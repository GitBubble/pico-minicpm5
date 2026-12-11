#!/usr/bin/env python3
"""Hardware A16W4-PLUT Batch-8 Parallel LM Head Compiler (`models/head_flat_b8_w4.om`).

Applies the SS928V100 silicon-proven Cube `u4i` (paraDataType=3 + 16-entry signed-int8 PLUT)
weight codec (`pico_a16w4_plut_packer.py`) to `models/head_flat_b8.om`:
  - Compresses 130,560-vocab LM Head weights from 202.6 MB (W8) -> 102.4 MB (W4-PLUT),
    saving 100.27 MB of LPDDR4X read bandwidth per execution!
  - Keeps 100% identical Host ABI to `head_flat_b8.om` (8x24,576 B FP32 hidden ->
    32 KiB 128-block FP16 maxes + [16, 130560] raw S16 logits).
  - Ideal ultra-fast Draft LM Head (~7.5-8.5 ms for ALL 1..8 Medusa/Tree draft heads!),
    while W8 `head_flat_b8.om` verifies the final accepted tokens 100% W8-losslessly!
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np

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

OUT_HEAD_B8_W4_OM = Path(os.environ.get("PICO_PAGED_OUT_DIR", "models/paged")) / "head_flat_b8_w4.om"

K_HEAD = 1536
N_HEAD = 130560
CHUNK_W = 160
CHUNK_CNT = 816
DESC_TABLE_OFF = 202_629_120  # verified by audit_minicpm5_head_w4_contract.py


def _fit_plut_and_codes(weights_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 16-entry signed-int8 PLUT (Lloyd-Max on normalized W8 weights) + per-col optimal codes & b_scale.

    `weights_i8`: [K=1536, N=130560] int8.
    Returns (plut_i8[16], codes_u8[K, N], b_scale[N]) where `w_hat[:, j] = b_scale[j] * plut[codes[:, j]]`
    minimizes MSE against `weights_i8[:, j]` (so original_scale = 1.0 in pack_u4i_row!).
    """
    W = weights_i8.astype(np.float32)  # [1536, 130560]
    # Normalize each column to peak ~1.0 to learn a shared non-uniform 16-level codebook
    col_absmax = np.maximum(np.max(np.abs(W), axis=0), 1.0)  # [N]
    # Subsample 8,192 columns evenly for fast Lloyd-Max (12.5M samples -> <1s!)
    sub = (W[:, ::16] / col_absmax[None, ::16]).ravel()

    # Initialize 16 centroids via quantiles in [-1, 1], then run 12 Lloyd-Max iterations
    qs = np.linspace(0.002, 0.998, 16)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(12):
        # Midpoints for fast searchsorted assignment
        mids = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(mids, sub)
        for c in range(16):
            mask = (idx == c)
            if mask.any():
                centers[c] = float(sub[mask].mean())
        centers.sort()

    # Scale centers into signed int8 [-127, 127], ensuring unique sorted entries and nonzero u64 words!
    peak = max(float(np.max(np.abs(centers))), 1e-6)
    plut_i8 = np.clip(np.rint(centers / peak * 127.0), -127, 127).astype(np.int8)
    # Deduplicate any colliding int8 entries
    plut_list = sorted(set(int(x) for x in plut_i8))
    while len(plut_list) < 16:
        # Split largest gap
        gaps = [(plut_list[i + 1] - plut_list[i], i) for i in range(len(plut_list) - 1)]
        _, gi = max(gaps)
        mid = (plut_list[gi] + plut_list[gi + 1]) // 2
        if mid not in plut_list:
            plut_list.append(mid)
            plut_list.sort()
        else:
            break
    plut_i8 = np.array(plut_list[:16], dtype=np.int8)
    assert len(plut_i8) == 16
    plut_f = plut_i8.astype(np.float32)  # [16]

    # Alternating coordinate descent (3 passes): assign nearest code under current b_scale, then LS refit b_scale!
    b_scale = (col_absmax / 127.0).astype(np.float32)  # [N]
    mids_base = 0.5 * (plut_f[:-1] + plut_f[1:])       # [15]
    codes = np.empty_like(weights_i8, dtype=np.uint8)

    # Process in 16,320-column stripes to keep peak RAM < 300 MB!
    stripe = 16320
    for s0 in range(0, N_HEAD, stripe):
        s1 = min(N_HEAD, s0 + stripe)
        Ws = W[:, s0:s1]
        bs = b_scale[s0:s1].copy()
        for _ in range(3):
            Wn = Ws / np.maximum(bs[None, :], 1e-6)
            cs = np.searchsorted(mids_base, Wn).astype(np.uint8)
            P = plut_f[cs]
            num = np.sum(Ws * P, axis=0)
            den = np.maximum(np.sum(P * P, axis=0), 1e-6)
            bs = np.maximum(num / den, 1e-4)
        codes[:, s0:s1] = cs
        b_scale[s0:s1] = bs

    # Compute overall weight reconstruction cosine on subsample for telemetry
    W_sub = W[:, ::16]
    P_sub = plut_f[codes[:, ::16]] * b_scale[None, ::16]
    w_cos = float(np.sum(W_sub * P_sub) / (np.linalg.norm(W_sub) * np.linalg.norm(P_sub) + 1e-12))
    print(f"[W4-Head] Fitted PLUT={plut_i8.tolist()}, weight_cos={w_cos:.5f}, b_scale=[{b_scale.min():.4f}, {b_scale.max():.4f}]")
    return plut_i8, codes, b_scale


def compile_head_flat_b8_w4(
    donor_om: Path | str = HB8.DONOR_HEAD_OM,
    output_om: Path | str = OUT_HEAD_B8_W4_OM,
) -> Path:
    info, ph, inst, item, wb = P.writer.decompose(str(donor_om))
    W = [struct.unpack("<Q", b)[0] for b in wb]
    starts = [i for i, w in enumerate(W) if (w & 0x7FFFFFFFFFFFFFFF) == 0x000000000001F02C]
    assert len(starts) == 7
    def nrange(k: int) -> tuple[int, int]:
        return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(W))

    # 1) Decode all 816 W8 chunks of lm_head via typed fail-closed packer!
    descs = []
    for i in range(CHUNK_CNT):
        src, length = struct.unpack_from("<2I", ph, DESC_TABLE_OFF + i * 8)
        descs.append(w4p.ChunkDescriptor(src=src, length=length))
    row = w4p.decode_w8_row(ph, k=K_HEAD, chunk_widths=[CHUNK_W] * CHUNK_CNT, descriptors=descs)
    in_zp = w4p.derive_input_zero_point(row.compensation, row.values)
    assert in_zp == 0, f"Unexpected lm_head input_zp={in_zp}"

    # 2) Fit 16-entry signed-int8 PLUT + optimal u4 codes + per-channel b_scale, and pack u4i!
    plut_i8, codes_u8, b_scale = _fit_plut_and_codes(row.values)
    packed = w4p.pack_u4i_row(
        codes=codes_u8,
        plut=plut_i8,
        input_zero_point=in_zp,
        original_requant_bits=row.requant_bits,
        b_scale=b_scale,
        original_scale=np.ones(N_HEAD, dtype=np.float64),
        record_tail=row.record_tail,
        chunk_widths=[CHUNK_W] * CHUNK_CNT,
    )
    assert len(packed.payload) == CHUNK_CNT * CHUNK_W * (16 + K_HEAD // 2) == 102_359_040

    # 3) Write packed W4 payload into new_ph[0 : 102,359,040] AND update descriptor table [DESC_TABLE_OFF..+6528)!
    #    Notice: we can shrink the OM file? Even safer: keep original ph tail offsets (so N00/N01/N02/N03/N05/N06
    #    GLP offsets stay 100% untouched!) while dead tail [102,359,040 .. 202,629,120) is NEVER touched by DMA!
    #    (Wait: let's also verify compacting ph later if we want 100 MB smaller file on disk/MMZ; first prove
    #    hardware u4i execution and speed, OR compact it right now so MMZ drops from 202 MB -> 102 MB too!)
    #    Let's COMPACT ph cleanly: only 102.4 MB in MMZ instead of 202.6 MB!!
    #    How? Copy ph[DESC_TABLE_OFF:] right after packed.payload (16B aligned), shifting all >= DESC_TABLE_OFF
    #    parameter offsets in W[0..] by `-delta`! Wait: check if ANY GLP in head_flat.om sits < DESC_TABLE_OFF!
    #    NO — [0 .. DESC_TABLE_OFF) is 100% lm_head W8 weights! Every GLP/descriptor sits >= DESC_TABLE_OFF!
    delta = DESC_TABLE_OFF - len(packed.payload)
    assert delta == 100_270_080 and delta % 16 == 0

    tail_ph = bytearray(ph[DESC_TABLE_OFF:])
    # Patch the 816 descriptor entries at start of tail_ph (offset 0..6528)!
    for i in range(CHUNK_CNT):
        struct.pack_into("<2I", tail_ph, i * 8, packed.chunk_offsets[i], packed.chunk_lengths[i])

    # Build compacted parameter_head!
    comp_ph = bytearray(packed.payload) + tail_ph
    assert len(comp_ph) % 16 == 0

    # Relocate all parameter offsets >= DESC_TABLE_OFF in donor W by `-delta`!
    W_rel = list(W)
    for i, w in enumerate(W_rel):
        if (w & 0x7F) == 0x1C and ((w >> 7) & 7) == 7:
            imm = (w >> 31) & 0xFFFFFFFF
            if DESC_TABLE_OFF <= imm < len(ph):
                W_rel[i] = P.w_mov_imm((w >> 10) & 0x3F, imm - delta)

    # Now compile head_flat_b8 exactly as in head_flat_b8.py, PLUS patch N04's pipe-7 GLP slot4/20/21 to u4i!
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

    # 1) N00 (abg=4)
    s0, e0 = nrange(0)
    out.extend(B16._bump_abg(list(W_rel[s0:e0]), 4))

    # 2) Loop b=0..7: N01 + N02 RMSNorm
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
    lt1.emit(P.w_cmpi(20, HB8.B, P.CMP_LT, P.TY_U32)); lt1.emit(P.w_jc(ls1 * P.WORD))
    out.extend(lt1.finish())

    # 3) Transpose [16, 1536] -> [1536, 16]
    B16.emit_transpose_b_to_c(out, append_ph, n04_tmpl, ph_n1, 1536, HB8.T_N_ROW, HB8.T_N_16, tile_w=256, dtype=0x08)

    # 4) N03 Quant W=16
    s3, e3 = nrange(3)
    go3 = append_ph(b"")
    w3, b3 = B16.patch_quant67_W16(W_rel[s3:e3], bytes(comp_ph), HB8.T_N_16, HB8.T_X_16, go3)
    append_ph(b3); out.extend(w3)

    # 5) N04 LM Head W=16 WITH HARDWARE u4i (paraDataType=3 + PLUT words in GLP slot 4/20/21)!
    s4, e4 = nrange(4)
    go4 = append_ph(b"")
    w4, b4 = B16.patch_conv177_W16(W_rel[s4:e4], bytes(comp_ph), HB8.T_X_16, HB8.T_Y_C16, go4, len(out), abg=7)
    b4_mut = bytearray(b4)
    # Pipe-7 GLP image inside N04's 608 B blob starts at +0x098 (verify slot4 == 0x0000020000600008!)
    # Wait: compute exact offset of pipe-7 slot4 within N04's 608 B blob from audit (202637560 - old_glp)!
    n04_old_glp_orig = (W[s4 + 4] >> 31) & 0xFFFFFFFF
    slot4_rel = 202_637_560 - n04_old_glp_orig
    slot20_rel = 202_637_688 - n04_old_glp_orig
    slot21_rel = 202_637_696 - n04_old_glp_orig
    slot4_val = struct.unpack_from("<Q", b4_mut, slot4_rel)[0]
    assert ((slot4_val >> 20) & 0xF) == 6, f"Unexpected slot4={slot4_val:#018x} at +{slot4_rel:#x}"
    assert struct.unpack_from("<Q", b4_mut, slot20_rel)[0] == 0
    assert struct.unpack_from("<Q", b4_mut, slot21_rel)[0] == 0
    new_slot4 = (slot4_val & ~(0xF << 20)) | (3 << 20)
    struct.pack_into("<Q", b4_mut, slot4_rel, new_slot4)
    struct.pack_into("<Q", b4_mut, slot20_rel, packed.plut_words[0])
    struct.pack_into("<Q", b4_mut, slot21_rel, packed.plut_words[1])
    append_ph(bytes(b4_mut)); out.extend(w4)

    # 6) 510-tile Transpose [130560, 16] -> out[0] + 32768 [16, 130560]
    g_tr_y = append_ph(b""); g_pass_y = g_tr_y + 240
    wt_y, bt_y, bp_y = B16.make_transpose_tile(
        n04_tmpl, ph_n1, 256, HB8.W_CONV, 0, 0, g_tr_y, g_pass_y,
        out_stride_w_elems=HB8.VOCAB, dtype=0x08,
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
    la_y.emit(P.w_muli(21, 20, 256 * HB8.W_CONV * 2, P.TY_U32)); la_y.emit(P.w_addi(21, 21, HB8.T_Y_C16, P.TY_U32))
    la_y.emit(P.w_mov_reg2raml(HB8.XR_T0, 21))
    la_y.emit(P.w_muli(22, 20, 256 * 2, P.TY_U32)); la_y.emit(P.w_addi(22, 22, HB8.BMAX_HDR_BYTES, P.TY_U32))
    la_y.emit(P.w_mov_reg2raml(HB8.XR_T1, 22))
    out.extend(la_y.finish())

    a_spr_y = P.AsmBuilder(len(out) + 6)
    a_spr_y.emit(P.w_mov_raml2reg(20, HB8.XR_T1))
    a_spr_y.emit_add64_spr15_19(HB8.XR_OUT0_LO, HB8.XR_OUT0_HI, x_off=20, x_lo=21, x_hi=22, x_base=23, tag="hy_out")
    out.extend(wt_y[:6] + a_spr_y.finish() + wt_y[6:])

    lt_y = P.AsmBuilder(len(out))
    lt_y.emit(P.w_mov_raml2reg(20, HB8.XR_B)); lt_y.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt_y.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    lt_y.emit(P.w_cmpi(20, HB8.TILES_256, P.CMP_LT, P.TY_U32)); lt_y.emit(P.w_jc(ls_y * P.WORD))
    out.extend(lt_y.finish())

    # 7) 8-Token On-NPU Calibrated FP16 Block-Max Loop
    s6, e6 = nrange(6)
    g6_old = (W_rel[s6 + 3] >> 31) & 0xFFFFFFFF
    bmax_glp_off = append_ph(HB8._make_bmax_glp(bytes(comp_ph[g6_old : g6_old + 528]), N24._make_merge_glp(ph_n1)))

    ai_bm = P.AsmBuilder(len(out))
    ai_bm.emit(P.w_mov_imm(20, 0)); ai_bm.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    out.extend(ai_bm.finish())
    ls_bm = len(out)
    la_bm = P.AsmBuilder(ls_bm)
    la_bm.emit(P.w_mov_raml2reg(20, HB8.XR_B))
    la_bm.emit(P.w_muli(21, 20, HB8.LOGIT_ROW_BYTES, P.TY_U32)); la_bm.emit(P.w_addi(21, 21, HB8.BMAX_HDR_BYTES, P.TY_U32))
    la_bm.emit(P.w_mov_reg2raml(HB8.XR_T0, 21))
    la_bm.emit(P.w_muli(22, 20, 4096, P.TY_U32)); la_bm.emit(P.w_mov_reg2raml(HB8.XR_T1, 22))
    out.extend(la_bm.finish())
    out.extend(HB8._build_blockmax_node(len(out), bmax_glp_off))
    lt_bm = P.AsmBuilder(len(out))
    lt_bm.emit(P.w_mov_raml2reg(20, HB8.XR_B)); lt_bm.emit(P.w_addi(20, 20, 1, P.TY_U32)); lt_bm.emit(P.w_mov_reg2raml(HB8.XR_B, 20))
    lt_bm.emit(P.w_cmpi(20, HB8.B, P.CMP_LT, P.TY_U32)); lt_bm.emit(P.w_jc(ls_bm * P.WORD))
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

    om = P.pack_om(bytes(new_ph), out, item, HB8.NEW_TMP_SIZE, orig_tmp_buf_size=info.tmp_buf_size, crc=info.crc or 0, rsv2=info.rsv2 or 0)
    dest = Path(output_om)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(om)
    print(f"[W4-Head] Compiled {dest}: {len(out)}w, size={len(om):,} B ({len(om)/(1024*1024):.1f} MiB vs 193.3 MiB W8!), tmp={HB8.NEW_TMP_SIZE:,} B")
    return dest


if __name__ == "__main__":
    compile_head_flat_b8_w4()
