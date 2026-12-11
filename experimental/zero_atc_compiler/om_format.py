#!/usr/bin/env python3
# coding: utf-8
"""
PICO .om container parser — CONFIRMED against the official SVP_NNN runtime header.

The 32-byte file header is `svp_npu_model_header` from the Pegasus board SDK
(`out/include/svp_npu/svp_npu_model_common.h`), verified self-consistent on 6 real
vendor OMs (lstm/yolov5/7/8/resnet50/rfcn):

    typedef struct {                 offset
        td_u32 magic;        // 0x00  "PICO" (0x4f434950 LE)
        td_u32 crc;          // 0x04  CRC (0 in the sample OMs)
        td_u32 model_size;   // 0x08  == total file size
        td_u32 param_size;   // 0x0c  size of the param region (weights + PICO instructions)
        td_u32 param_offset; // 0x10  start of the param region (0x20 in all samples)
        td_u32 tmp_buf_size; // 0x14  runtime scratch (work/tmp) buffer to allocate
        td_u32 rsv1;         // 0x18  reserved (often == model_size; rfcn differs)
        td_u32 rsv2;         // 0x1c  reserved (0; rfcn non-zero)
    } svp_npu_model_header;  // 32 bytes (0x20)

OM layout (official):

    0x00            svp_npu_model_header (32B)
    param_offset    PARAM region [param_offset, param_offset+param_size): weights + PICO instruction
                    stream. The leading 16B-stride entries seen here are inside this region (per-IO /
                    quant params), NOT part of the header.
    param_end..EOF  TLV ITEM region: a list of model items parsed by svp_npu_model_read_* — carries
                    net_info (incl. **instr_offset / instr_size / instr_num** = the exact instruction
                    segment), input/output info, mapper_arch / mapper_version, model_name, etc.
                    Its on-disk TLV encoding is not yet decoded; the 2nd "PICO_x.x …(INST_x.x.x)"
                    banner + model name are extracted heuristically below.

Once the item TLV wire format is decoded, `instr_offset/instr_size` will slice the instruction
stream out of the param region exactly (today the differential harness treats the whole param region
as body, which is fine for weight-light single-op models). That item parse is the next W3/W2 step and
the blueprint for the W5 `PackPicoOm` writer.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

PICO_MAGIC = b"PICO"
HEADER_SIZE = 0x20            # sizeof(svp_npu_model_header)
PARAM_ENTRY_SIZE = 16
PARAM_CLIP_SENTINEL = 0x7FFFFFFF

# PICO instructions are a fixed 8-byte word (confirmed: instr_size/instr_num == 8 on all sample OMs).
INSTR_WORD_SIZE = 8

# Item TLV wire format (characterized from real OMs, EOF-aligned on lstm/yolov*):
#   item = id:u8, tag:u8, value
# The value size is encoded in the top bits of the tag (tag & 0xE0):
ITEM_SIZE_1B = 0x20
ITEM_SIZE_2B = 0x40
ITEM_SIZE_4B = 0x60
ITEM_SIZE_STR = 0x80   # value = len:u8 + len bytes
ITEM_SIZE_2B_ALT = 0xA0  # observed on net/layer section headers (treated as 2B)
ITEM_SIZE_4B_ALT = 0xC0  # treated as 4B

# Confirmed item ids (value matched against the header / known strings):
ITEM_NAMES = {
    0x06: "build_banner",     # "Mapper Version ... (PICO_1.0) ...(INST_2.0.9)"
    0x07: "tmp_buf_size",     # == header tmp_buf_size
    0x0D: "model_name",
    0x43: "instr_offset",     # net: offset of the instruction stream within the param region
    0x44: "instr_size",       # net: byte size of the instruction stream
    0x45: "instr_num",        # net: instruction count (instr_size / instr_num == 8)
}


@dataclass
class ParamEntry:
    """A 16B entry at the start of the param region (HYPOTHESIS: per-IO / quant params)."""
    index: int
    col0_i32: int
    a_u16: int
    b_u16: int
    zero_u32: int
    tail_u32: int


@dataclass
class ModelItem:
    """One TLV item from the OM item region: id:u8, tag:u8, value (int or bytes)."""
    id: int
    tag: int
    name: Optional[str]
    value: object
    end: int


def _parse_items(data: bytes, start: int) -> Tuple[List[ModelItem], bool]:
    """Walk the item region as a list of {id:u8, tag:u8, value} TLVs (value size from tag & 0xE0).

    Returns (items, eof_aligned). Stops on an unknown tag class (deeper net/layer sections in some
    models use tags not yet decoded; the instruction items 0x43/0x44/0x45 appear before any of those).
    """
    items: List[ModelItem] = []
    off, n = start, len(data)
    while off + 2 <= n:
        iid, tag = data[off], data[off + 1]
        hi = tag & 0xE0
        off += 2
        if hi == ITEM_SIZE_1B:
            if off + 1 > n:
                break
            value: object = data[off]
            off += 1
        elif hi in (ITEM_SIZE_2B, ITEM_SIZE_2B_ALT):
            if off + 2 > n:
                break
            value = struct.unpack_from("<H", data, off)[0]
            off += 2
        elif hi in (ITEM_SIZE_4B, ITEM_SIZE_4B_ALT):
            if off + 4 > n:
                break
            value = struct.unpack_from("<I", data, off)[0]
            off += 4
        elif hi == ITEM_SIZE_STR:
            if off + 1 > n:
                break
            ln = data[off]
            off += 1
            if off + ln > n:
                break
            value = data[off:off + ln]
            off += ln
        else:
            break  # unknown tag class -> stop
        items.append(ModelItem(iid, tag, ITEM_NAMES.get(iid), value, off))
    return items, off == n


@dataclass
class OmInfo:
    path: str
    file_size: int
    magic_ok: bool
    # --- svp_npu_model_header (official) ---
    crc: Optional[int] = None
    model_size: Optional[int] = None        # 0x08, == file size
    param_size: Optional[int] = None        # 0x0c
    param_offset: Optional[int] = None      # 0x10, start of param region
    tmp_buf_size: Optional[int] = None      # 0x14, runtime scratch buffer
    rsv1: Optional[int] = None              # 0x18
    rsv2: Optional[int] = None              # 0x1c
    # --- derived ---
    param_end: Optional[int] = None         # param_offset + param_size
    param_entries: List[ParamEntry] = field(default_factory=list)
    # --- item region (TLV: svp_npu_model_read_*) ---
    items: List[ModelItem] = field(default_factory=list)
    items_eof_aligned: bool = False
    instr_offset: Optional[int] = None   # offset of the instruction stream within the param region
    instr_size: Optional[int] = None     # byte size of the instruction stream
    instr_num: Optional[int] = None      # instruction count (instr_size / instr_num == 8)
    # --- trailer (kept for the version banner) ---
    trailer_offset: Optional[int] = None
    version_banner: Optional[str] = None
    model_name: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def param_bytes(self, data: bytes) -> bytes:
        """The param region (weights + PICO instruction stream)."""
        if self.param_offset is None or self.param_size is None:
            return b""
        return data[self.param_offset:self.param_offset + self.param_size]

    def instr_bytes(self, data: bytes) -> bytes:
        """The PICO instruction stream, sliced exactly via instr_offset/instr_size (8-byte words)."""
        if self.param_offset is None or self.instr_offset is None or self.instr_size is None:
            return b""
        s = self.param_offset + self.instr_offset
        return data[s:s + self.instr_size]

    # Backwards-compatible alias used by diff_inst (the differential harness diffs the param region).
    def body_bytes(self, data: bytes) -> bytes:
        return self.param_bytes(data)


def parse_om(path: str | Path) -> Tuple[OmInfo, bytes]:
    path = str(path)
    data = Path(path).read_bytes()
    info = OmInfo(path=path, file_size=len(data), magic_ok=data[:4] == PICO_MAGIC)
    if not info.magic_ok or len(data) < HEADER_SIZE:
        info.warnings.append("missing PICO magic / file shorter than header")
        return info, data

    (magic, info.crc, info.model_size, info.param_size,
     info.param_offset, info.tmp_buf_size, info.rsv1, info.rsv2) = struct.unpack_from("<8I", data, 0)

    if info.model_size != info.file_size:
        info.warnings.append(
            f"model_size(0x08)={info.model_size:#x} != file_size={info.file_size:#x}")

    if info.param_offset is not None and info.param_size is not None:
        info.param_end = info.param_offset + info.param_size
        if info.param_end > info.file_size:
            info.warnings.append(
                f"param region end {info.param_end:#x} exceeds file_size {info.file_size:#x}")

    # Leading 16B-stride entries inside the param region (HYPOTHESIS: per-IO / quant params).
    off = info.param_offset or HEADER_SIZE
    entries: List[ParamEntry] = []
    while off + PARAM_ENTRY_SIZE <= len(data):
        tail = struct.unpack_from("<I", data, off + 12)[0]
        if tail != PARAM_CLIP_SENTINEL:
            break
        c0 = struct.unpack_from("<i", data, off)[0]
        a, b = struct.unpack_from("<HH", data, off + 4)
        z = struct.unpack_from("<I", data, off + 8)[0]
        entries.append(ParamEntry(len(entries), c0, a, b, z, tail))
        off += PARAM_ENTRY_SIZE
    info.param_entries = entries

    # Item region (TLV) after the param region: id:u8, tag:u8, value.
    if info.param_end is not None and info.param_end <= len(data):
        info.items, info.items_eof_aligned = _parse_items(data, info.param_end)
        for it in info.items:
            if it.id == 0x43 and info.instr_offset is None:
                info.instr_offset = it.value
            elif it.id == 0x44 and info.instr_size is None:
                info.instr_size = it.value
            elif it.id == 0x45 and info.instr_num is None:
                info.instr_num = it.value
            elif it.id == 0x0D and info.model_name is None and isinstance(it.value, (bytes, bytearray)):
                info.model_name = it.value.rstrip(b"\x00").decode("latin1", "replace")
        if info.instr_offset is not None and info.instr_size is not None and info.param_size is not None:
            if info.instr_offset + info.instr_size != info.param_size:
                info.warnings.append("instr_offset+instr_size != param_size")
        if info.instr_size and info.instr_num:
            ratio = info.instr_size / info.instr_num
            if abs(ratio - INSTR_WORD_SIZE) > 1e-6:
                info.warnings.append(f"instr word size {ratio:.2f} != {INSTR_WORD_SIZE}B")

    # Trailer: second PICO occurrence (version banner) if present.
    picos = [m.start() for m in re.finditer(PICO_MAGIC, data)]
    if len(picos) > 1:
        info.trailer_offset = picos[1]
        banner = data[picos[1]:picos[1] + 64]
        m = re.search(rb"PICO_[0-9.]+\)[^\x00]*INST_[0-9.]+\)", banner)
        if m:
            info.version_banner = m.group(0).decode("latin1")
        nm = re.search(rb"\x0d[\x80-\xff].([\x20-\x7e]{2,64})\x00", data[picos[1]:picos[1] + 256])
        if nm:
            info.model_name = nm.group(1).decode("latin1")

    return info, data


def _hx(v: Optional[int]) -> str:
    return f"{v:#x}" if v is not None else "?"


def describe(info: OmInfo) -> str:
    lines = [
        f"path           : {info.path}",
        f"file_size      : {_hx(info.file_size)} ({info.file_size})",
        f"magic_ok       : {info.magic_ok}",
        f"crc            : {_hx(info.crc)}",
        f"model_size     : {_hx(info.model_size)}",
        f"param_offset   : {_hx(info.param_offset)}",
        f"param_size     : {_hx(info.param_size)}",
        f"param_end      : {_hx(info.param_end)}",
        f"tmp_buf_size   : {_hx(info.tmp_buf_size)}",
        f"rsv1/rsv2      : {_hx(info.rsv1)} / {_hx(info.rsv2)}",
        f"param_entries  : {len(info.param_entries)} x {PARAM_ENTRY_SIZE}B (param-region head; hypothesis)",
        f"items          : {len(info.items)} (eof_aligned={info.items_eof_aligned})",
        f"instr_offset   : {_hx(info.instr_offset)} (within param region)",
        f"instr_size     : {_hx(info.instr_size)}",
        (f"instr_num      : {_hx(info.instr_num)}  ({info.instr_size / info.instr_num:.1f} B/instr)"
         if info.instr_num else "instr_num      : ?"),
        f"trailer_offset : {_hx(info.trailer_offset)}",
        f"version_banner : {info.version_banner}",
        f"model_name     : {info.model_name}",
    ]
    if info.warnings:
        lines.append("warnings       : " + "; ".join(info.warnings))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        info, _ = parse_om(p)
        print(describe(info))
        print("-" * 60)
