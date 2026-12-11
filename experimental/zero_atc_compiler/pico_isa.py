#!/usr/bin/env python3
"""SS928V100-verified PICO ISA assembler, branch relocator, and OM patcher.

Encodes all silicon-proven hardware rules for Hi3403/SS928V100 (DPICO V100/V101):
  1. Non-branch 64-bit words MUST have even bit parity (bit63 = popcount(w[62:0]) & 1).
  2. Conditional branches jc (0x25) / jnc (0x26) MUST have bit63 = 1.
  3. Unconditional jmp (0x24) MUST have bit63 = 0.
  4. Total instruction stream word count MUST be even (16-byte aligned).
  5. andi (0x13) type[7:10] = 0 (matching ATC ScatterND).
  6. 64-bit physical MMZ addresses cross 4 GiB (0xD0000000..0x23FFFFFFF) -> always add
     with explicit unsigned carry into spr19!
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from . import om_container as writer
    from . import om_format
except ImportError:
    import om_container as writer  # type: ignore[no-redef]
    import om_format  # type: ignore[no-redef]

WORD = 8
BRANCH_OPS = {0x24, 0x25, 0x26, 0x27}

# Data types (bits[7:10])
TY_U2I = 0
TY_S8 = 6
TY_U8 = 7
TY_S16 = 8
TY_U16 = 9
TY_F16 = 10
TY_S32 = 11
TY_U32 = 12
TY_F32 = 13

# Compare predicates (bits[23:28])
CMP_EQ = 0
CMP_NE = 1
CMP_LT = 2
CMP_GT = 3
CMP_GE = 4
CMP_LE = 5

# Pipes (bits[7:10] for eset/ewait/frvbg/sglp/ldgp)
PIPE_S = 0
PIPE_XR = 1
PIPE_DLD = 2
PIPE_PLD = 3
PIPE_DST = 4
PIPE_UBT = 5
PIPE_UBM = 6
PIPE_M = 7
PIPE_V = 8

# Base address types (ldxr / dld / dstr)
BASE_INST = 0
BASE_TEMP = 1
BASE_TASKINFO = 2
BASE_INOUT = 3


def w_parity(word: int) -> int:
    low = word & ((1 << 63) - 1)
    return low | ((bin(low).count("1") & 1) << 63)


def w_nop() -> int:
    return 0x21


def w_bar() -> int:
    return w_parity(0x28 | (PIPE_V << 7))  # 0x8000000000000428 (matches softmax w3930!)


# --- MOV (0x1C) ---
def w_mov_reg(xd: int, xs: int) -> int:
    return w_parity(0x1C | (0 << 7) | (xd << 10) | (xs << 31))


def w_mov_reg2ram(xaddr: int, xval: int) -> int:
    """MOV mode=1 (reg2ram): store Xval into XRAM[Xaddr] (to be silicon-verified)."""
    return w_parity(0x1C | (1 << 7) | (xaddr << 10) | (xval << 31))


def w_mov_reg2raml(ram_addr: int, xs: int) -> int:
    """MOV mode=2 (reg2raml): store Xs into constant XRAM[ram_addr]."""
    return w_parity(0x1C | (2 << 7) | ((ram_addr & 0xFFFF) << 10) | (xs << 31))


def w_mov_rram2reg(xd: int, xaddr: int) -> int:
    """MOV mode=3 (rram2reg): load Xd from XRAM[Xaddr]."""
    return w_parity(0x1C | (3 << 7) | (xd << 10) | (xaddr << 31))


def w_mov_raml2reg(xd: int, ram_addr: int) -> int:
    """MOV mode=4 (raml2reg): load Xd from constant XRAM[ram_addr]."""
    return w_parity(0x1C | (4 << 7) | (xd << 10) | ((ram_addr & 0xFFFFFFFF) << 31))


def w_mov_reg2spr(spr: int, xs: int) -> int:
    return w_parity(0x1C | (5 << 7) | (spr << 10) | (xs << 31))


def w_mov_spr2reg(xd: int, spr: int) -> int:
    return w_parity(0x1C | (6 << 7) | (xd << 10) | (spr << 31))


def w_mov_imm(xd: int, imm32: int) -> int:
    return w_parity(0x1C | (7 << 7) | (xd << 10) | ((imm32 & 0xFFFFFFFF) << 31))


# --- Scalar ALU ---
def w_add(xd: int, xn: int, xm: int, dtype: int = TY_U32) -> int:
    return w_parity(0x00 | (dtype << 7) | (xd << 11) | (xn << 17) | (xm << 23))


def w_addi(xd: int, xn: int, imm32: int, dtype: int = TY_U32) -> int:
    return w_parity(0x02 | (dtype << 7) | (xd << 11) | (xn << 17) | ((imm32 & 0xFFFFFFFF) << 31))


def w_sub(xd: int, xn: int, xm: int, dtype: int = TY_S32) -> int:
    return w_parity(0x04 | (dtype << 7) | (xd << 11) | (xn << 17) | (xm << 23))


def w_subi(xd: int, xn: int, imm32: int, dtype: int = TY_U32) -> int:
    return w_parity(0x06 | (dtype << 7) | (xd << 11) | (xn << 17) | ((imm32 & 0xFFFFFFFF) << 31))


def w_mul(xd: int, xn: int, xm: int, dtype: int = TY_U32) -> int:
    return w_parity(0x08 | (dtype << 7) | (xd << 11) | (xn << 17) | (xm << 23))


def w_muli(xd: int, xn: int, imm32: int, dtype: int = TY_U32) -> int:
    return w_parity(0x09 | (dtype << 7) | (xd << 11) | (xn << 17) | ((imm32 & 0xFFFFFFFF) << 31))


def w_div(xd: int, xr: int, xn: int, xm: int, dtype: int = TY_U32) -> int:
    """Xd = Xn / Xm, Xr = Xn % Xm."""
    return w_parity(0x0B | (dtype << 7) | (xd << 11) | (xr << 17) | (xn << 23) | (xm << 29))


def w_cmp(xa: int, xb: int, pred: int, dtype: int = TY_U32) -> int:
    return w_parity(0x10 | (dtype << 7) | (xa << 11) | (xb << 17) | (pred << 23))


def w_cmpi(xa: int, imm32: int, pred: int, dtype: int = TY_U32) -> int:
    return w_parity(0x11 | (dtype << 7) | (xa << 11) | (pred << 23) | ((imm32 & 0xFFFFFFFF) << 31))


def w_andi(xd: int, xn: int, imm32: int) -> int:
    # Silicon rule: type[7:10] = 0
    return w_parity(0x13 | (0 << 7) | (xd << 11) | (xn << 17) | ((imm32 & 0xFFFFFFFF) << 31))


def w_shli(xd: int, xn: int, imm5: int) -> int:
    return w_parity(0x19 | (0 << 7) | (xd << 11) | (xn << 17) | ((imm5 & 0x1F) << 23))


def w_shri(xd: int, xn: int, imm5: int, dtype: int = TY_U32) -> int:
    return w_parity(0x1B | (dtype << 7) | (xd << 11) | (xn << 17) | ((imm5 & 0x1F) << 23))


def w_cvt_f16_s32(xd: int, xn: int, exp: int) -> int:
    """Convert FP16 in Xn[15:0] to Q{exp} signed int32 in Xd (mode=6)."""
    return w_parity(0x20 | (6 << 7) | (xd << 11) | (xn << 17) | ((exp & 0x3F) << 23))


def w_cvt_s32_f16(xd: int, xn: int, exp: int) -> int:
    """Convert Q{exp} signed int32 in Xn to FP16 in Xd[15:0] (mode=2)."""
    return w_parity(0x20 | (2 << 7) | (xd << 11) | (xn << 17) | ((exp & 0x3F) << 23))


def w_neg_f16(xd: int, xn: int) -> int:
    return w_parity(0x56 | (TY_F16 << 7) | (xd << 11) | (xn << 17))


# --- Control / Branch (DO NOT apply w_parity!) ---
def w_jmp(target_byte: int) -> int:
    return 0x24 | ((target_byte & 0xFFFFFFFF) << 31)  # bit63 = 0


def w_jc(target_byte: int) -> int:
    return 0x25 | ((target_byte & 0xFFFFFFFF) << 31) | (1 << 63)  # bit63 = 1


def w_jnc(target_byte: int) -> int:
    return 0x26 | ((target_byte & 0xFFFFFFFF) << 31) | (1 << 63)  # bit63 = 1


# --- Sync / VA / BG / GLP / XRAM ---
def w_enew(eid: int) -> int:
    return w_parity(0x29 | (eid << 11))


def w_eset(pipe: int, eid: int) -> int:
    return w_parity(0x2A | (pipe << 7) | (eid << 11))


def w_ewait(pipe: int, eid: int) -> int:
    return w_parity(0x2B | (pipe << 7) | (eid << 11))


def w_fset(pipe: int, fid: int, val: int) -> int:
    return w_parity(0x2C | (pipe << 7) | ((fid & 0x1F) << 11) | ((val & 1) << 16))


def w_actva(va_off: int = 0) -> int:
    return w_parity(0x2D | (PIPE_S << 7) | ((va_off & 0x1FFFFF) << 11))


def w_allocbg(count: int) -> int:
    return w_parity(0x2E | (PIPE_S << 7) | ((count & 0xF) << 11))


def w_frvbg(pipe: int, bgid: int) -> int:
    return w_parity(0x30 | (pipe << 7) | ((bgid & 0xF) << 11))


def w_ldxr(base_type: int, xd_xram: int, xsrc: int, xlen: int) -> int:
    return w_parity(0x1D | (base_type << 7) | (xd_xram << 11) | (xsrc << 17) | (xlen << 23))


def w_ldgp(pipe: int, glpid: int, xlen: int, xraddr: int) -> int:
    return w_parity(0x31 | (pipe << 7) | (xlen << 11) | ((xraddr & 0xFFFF) << 17) | ((glpid & 0xFF) << 33))


def w_sglp(pipe: int, glpid: int, xn: int, xm: int) -> int:
    return w_parity(0x32 | (pipe << 7) | (xn << 11) | (xm << 17) | ((glpid & 0xFF) << 23))


# --- DMA / Vector ---
def w_dld(base_type: int, xd: int, xsrc: int, xt: int, swid: int = 0) -> int:
    return w_parity(0x4E | (base_type << 7) | (xd << 11) | (xsrc << 17) | (xt << 23) | ((swid & 1) << 35))


def w_dstr(base_type: int, xd64: int, src_udt: int = 0) -> int:
    return w_parity(0x52 | (base_type << 7) | (xd64 << 11) | ((src_udt & 1) << 17))


def w_vmax_f16(xd_scalar_reg: int, xn_ub: int, xt_len: int, xm_mode: int = 4) -> int:
    """Matches softmax w3923: 80000000c2105d3a (ty=f16, Xd=11, Xn=8, Xm=4, Xt=6)."""
    return w_parity(0x3A | (TY_F16 << 7) | (xd_scalar_reg << 11) | (xn_ub << 17) | (xm_mode << 23) | (xt_len << 29))


def w_vexp_f16(xd_ub: int, xn_ub: int, xt_len: int, tail_xt: int = 16) -> int:
    """Matches softmax w3931: 8000000203104535 (ty=f16, Xd=8, Xn=8, Xm=6(len), Xt=16)."""
    return w_parity(0x35 | (TY_F16 << 7) | (xd_ub << 11) | (xn_ub << 17) | (xt_len << 23) | (tail_xt << 29))


def w_vsemad_f16(xd_ub: int, xn_ub: int, xa_mul: int, xt_len: int, xb_add: int) -> int:
    """Matches softmax w3929/w3944: UB[Xd][0..Xt-1] = Xa_f16 * UB[Xn][0..Xt-1] + Xb_f16."""
    return w_parity(0x3D | (TY_F16 << 7) | (xd_ub << 11) | (xn_ub << 17) | (xa_mul << 23) | (xt_len << 29) | (xb_add << 35))


def w_vvasltc(xd: int, xn: int, xm: int, xt: int, mask_en: int = 0) -> int:
    """Matches q_rope w2966: 80000000879a603e."""
    return w_parity(0x3E | (TY_U2I << 7) | (xd << 11) | (xn << 17) | (xm << 23) | (xt << 29) | ((mask_en & 1) << 36))


class AsmBuilder:
    """Tiny symbolic assembler for PICO 64-bit word blocks with local labels."""

    def __init__(self, base_word: int = 0):
        self.base_word = base_word
        self.words: List[int] = []
        self.labels: Dict[str, int] = {}
        self.fixups: List[Tuple[int, int, str]] = []  # (local_idx, op, label)

    def cur_word(self) -> int:
        return self.base_word + len(self.words)

    def label(self, name: str):
        assert name not in self.labels, f"Duplicate label: {name}"
        self.labels[name] = self.cur_word()

    def emit(self, word: int):
        self.words.append(word)

    def extend(self, seq: Iterable[int]):
        self.words.extend(seq)

    def jmp(self, label: str):
        self.fixups.append((len(self.words), 0x24, label))
        self.words.append(0)

    def jc(self, label: str):
        self.fixups.append((len(self.words), 0x25, label))
        self.words.append(0)

    def jnc(self, label: str):
        self.fixups.append((len(self.words), 0x26, label))
        self.words.append(0)

    def emit_add64_spr15_19(
        self,
        base_lo_xram: int,
        base_hi_xram: int,
        x_off: int,
        x_lo: int,
        x_hi: int,
        x_base: int,
        tag: str,
    ):
        """Compute 64-bit (base_lo, base_hi) + x_off with unsigned carry and load spr15/spr19."""
        self.emit(w_mov_raml2reg(x_base, base_lo_xram))
        self.emit(w_mov_raml2reg(x_hi, base_hi_xram))
        self.emit(w_add(x_lo, x_base, x_off, TY_U32))
        self.emit(w_cmp(x_lo, x_base, CMP_LT, TY_U32))
        self.jnc(f"nc_{tag}")
        self.emit(w_addi(x_hi, x_hi, 1, TY_U32))
        self.label(f"nc_{tag}")
        self.emit(w_mov_reg2spr(15, x_lo))
        self.emit(w_mov_reg2spr(19, x_hi))

    def pad_even(self):
        if len(self.words) % 2 != 0:
            self.emit(w_nop())

    def finish(self, base_word: Optional[int] = None) -> List[int]:
        if base_word is not None:
            shift = base_word - self.base_word
        else:
            shift = 0
        out = list(self.words)
        for idx, op, lbl in self.fixups:
            assert lbl in self.labels, f"Unresolved label: {lbl}"
            target_byte = (self.labels[lbl] + shift) * WORD
            if op == 0x24:
                out[idx] = w_jmp(target_byte)
            elif op == 0x25:
                out[idx] = w_jc(target_byte)
            elif op == 0x26:
                out[idx] = w_jnc(target_byte)
            else:
                raise ValueError(f"Unsupported branch op {op:#x}")
        return out


def relocate_slice(
    words: Sequence[int],
    old_start: int,
    new_start: int,
    global_target_map: Optional[Dict[int, int]] = None,
) -> List[int]:
    """Relocate all branches in a contiguous slice moved from old_start -> new_start.

    If a branch targets outside [old_start, old_start + len(words)], it is resolved
    via `global_target_map` (old_word -> new_word), failing closed if missing.
    """
    delta_bytes = (new_start - old_start) * WORD
    old_lo = old_start * WORD
    old_hi = (old_start + len(words)) * WORD
    out = []
    for w in words:
        op = w & 0x7F
        if op in BRANCH_OPS:
            target = (w >> 31) & 0xFFFFFFFF
            if old_lo <= target <= old_hi:
                nt = (target + delta_bytes) & 0xFFFFFFFF
            elif global_target_map is not None and (target // WORD) in global_target_map:
                nt = (global_target_map[target // WORD] * WORD) & 0xFFFFFFFF
            else:
                raise AssertionError(
                    f"Branch target word {target // WORD} outside slice [{old_start}, {old_start + len(words)}]"
                )
            w = (w & ~(0xFFFFFFFF << 31)) | (nt << 31)  # preserve bit63!
        out.append(w)
    return out


def patch_item_tlv(
    item: bytes,
    ph_len: int,
    instr_len: int,
    instr_words: int,
    tmp_buf_size: int,
    orig_tmp_buf_size: Optional[int] = None,
    node_start_map: Optional[Dict[int, int]] = None,
) -> bytes:
    """Update Item TLV stream offsets, tmp_buf_size (0x07), optional node bounds, and EOF footer."""
    buf = bytearray(item)
    parsed, _ = om_format._parse_items(bytes(buf), 0)
    stream_direct = {
        0x43: ph_len,
        0x44: instr_len,
        0x45: instr_words,
    }
    for rec in parsed:
        if not isinstance(rec.value, int):
            continue
        width = writer._width(rec.tag)
        if width != 4:
            continue
        if rec.id in stream_direct:
            buf[rec.end - width : rec.end] = stream_direct[rec.id].to_bytes(width, "little")
        elif rec.id == 0x07 and (orig_tmp_buf_size is None or rec.value == orig_tmp_buf_size):
            buf[rec.end - width : rec.end] = tmp_buf_size.to_bytes(width, "little")
        elif rec.id in (0x27, 0x28) and node_start_map is not None:
            old_w = rec.value // WORD
            if old_w in node_start_map:
                buf[rec.end - width : rec.end] = (node_start_map[old_w] * WORD).to_bytes(width, "little")
    model_size = writer.HEADER_SIZE + ph_len + instr_len + len(buf)
    buf[-4:] = int(model_size - 6).to_bytes(4, "little")
    return bytes(buf)


def pack_om(
    param_head: bytes,
    words: Sequence[int],
    orig_item: bytes,
    tmp_buf_size: int,
    *,
    orig_tmp_buf_size: Optional[int] = None,
    crc: int = 0,
    rsv2: int = 0,
    node_start_map: Optional[Dict[int, int]] = None,
) -> bytes:
    """Pack modified param_head + instruction words + item TLV into a valid SS928V100 .om."""
    assert len(words) % 2 == 0, f"SS928V100 requires even instruction word count, got {len(words)}"
    assert len(param_head) % 16 == 0, f"param_head must be 16B-aligned, got {len(param_head)}"
    instr_bytes = b"".join(struct.pack("<Q", w) for w in words)
    new_item = patch_item_tlv(
        orig_item,
        len(param_head),
        len(instr_bytes),
        len(words),
        tmp_buf_size,
        orig_tmp_buf_size=orig_tmp_buf_size,
        node_start_map=node_start_map,
    )
    om = writer.build_om(param_head, instr_bytes, new_item, tmp_buf_size, crc=crc, rsv2=rsv2)
    return om
