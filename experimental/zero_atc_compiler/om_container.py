"""Minimal self-contained PICO .om container pack/decompose helpers.

Provides the exact subset needed by the Zero-ATC PICO ISA compilers without any
external framework dependencies:
  - `HEADER_SIZE`, `HEADER_FMT`, `PICO_MAGIC_LE`, `WORD`
  - `_width(tag)`
  - `decompose(path)` -> `(OmInfo, param_head, instr_bytes, item_region, instr_words)`
  - `build_om(param_head, instr, item_region, tmp_buf_size, crc=0, rsv2=0)`
"""
from __future__ import annotations

import struct
from typing import List, Tuple

try:
    from .om_format import OmInfo, parse_om
except ImportError:
    from om_format import OmInfo, parse_om

HEADER_SIZE = 0x20
HEADER_FMT = "<8I"
PICO_MAGIC_LE = 0x4F434950  # b"PICO"
WORD = 8


def _width(tag: int) -> int:
    hi = tag & 0xE0
    if hi == 0x20:
        return 1
    if hi in (0x40, 0xA0):
        return 2
    if hi in (0x60, 0xC0):
        return 4
    return 0


def build_om(
    param_head: bytes,
    instr: bytes,
    item_region: bytes,
    tmp_buf_size: int,
    crc: int = 0,
    rsv2: int = 0,
) -> bytes:
    """Stitch a loadable PICO .om container: header(32B) | param_head | instr | item_region."""
    param_offset = HEADER_SIZE
    param_size = len(param_head) + len(instr)
    model_size = param_offset + param_size + len(item_region)
    rsv1 = model_size
    hdr = struct.pack(
        HEADER_FMT,
        PICO_MAGIC_LE,
        crc,
        model_size,
        param_size,
        param_offset,
        tmp_buf_size,
        rsv1,
        rsv2,
    )
    return hdr + param_head + instr + item_region


def decompose(path: str) -> Tuple[OmInfo, bytes, bytes, bytes, List[bytes]]:
    """Split an .om file into `(info, param_head, instr_bytes, item_region, instr_words)`."""
    info, data = parse_om(path)
    s = info.param_offset + info.instr_offset
    param_head = data[info.param_offset : s]
    instr = data[s : info.param_end]
    item_region = data[info.param_end :]
    words = [instr[i * WORD : i * WORD + WORD] for i in range(len(instr) // WORD)]
    return info, param_head, instr, item_region, words
