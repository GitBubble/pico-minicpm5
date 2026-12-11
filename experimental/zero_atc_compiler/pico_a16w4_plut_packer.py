#!/usr/bin/env python3
"""Typed, fail-closed A16W4/u4i parameter codec for PICO Cube rows.

This module contains no OM/container mutation.  It implements the parameter
payload law qualified by ``build_qwen35_l9_s4_allrows.py``:

* each output channel has a 16-byte record;
* record bytes 8:16 are preserved after recognizing their family;
* u4i codes use the tile32 layout (even K in the low nibble);
* compensation is ``-input_zp * sum(plut[codes])``;
* the duplicated requant field is an fp16 bit pattern, rescaled by
  ``b_scale / original_scale``;
* each chunk is exactly ``width * (16 + K / 2)`` bytes; and
* the signed-int8, 16-entry PLUT is serialized as two little-endian u64s.

All public codecs raise :class:`ContractError` before returning a partial
result when a shape, range, record-family, or arithmetic invariant fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import struct
from typing import Sequence

import numpy as np


RECORD_BYTES = 16
PLUT_ENTRIES = 16
RECORD_MARKER = 0x7FFFFFFF


class ContractError(ValueError):
    """The supplied parameter bytes do not prove the A16W4 contract."""


class RecordFamily(str, Enum):
    SENTINEL = "sentinel"
    EXTENDED = "extended"


@dataclass(frozen=True)
class ChunkDescriptor:
    """One parameter-head ``(src, length)`` pair."""

    src: int
    length: int


@dataclass(frozen=True)
class DecodedRow:
    """Decoded channel records and K-by-N values/codes for one row."""

    k: int
    n: int
    chunk_widths: tuple[int, ...]
    compensation: np.ndarray
    requant_bits: np.ndarray
    record_tail: np.ndarray
    values: np.ndarray
    family: RecordFamily


@dataclass(frozen=True)
class PackedU4IRow:
    """Contiguous u4i payload plus typed metadata needed by a caller."""

    payload: bytes
    chunk_offsets: tuple[int, ...]
    chunk_lengths: tuple[int, ...]
    compensation: np.ndarray
    requant_bits: np.ndarray
    family: RecordFamily
    plut_words: tuple[int, int]


@dataclass(frozen=True)
class RechunkedU4IRow:
    """A decoded u4i row serialized with a different physical chunk plan."""

    payload: bytes
    chunk_offsets: tuple[int, ...]
    chunk_lengths: tuple[int, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _integer_array(value: object, *, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value)
    _require(array.shape == shape, f"{name} shape {array.shape} != {shape}")
    _require(array.dtype.kind in "iu", f"{name} must have an integer dtype")
    return array


def _float_vector(value: object, *, name: str, n: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    _require(array.shape == (n,), f"{name} shape {array.shape} != ({n},)")
    _require(bool(np.isfinite(array).all()), f"{name} contains non-finite values")
    _require(bool((array > 0).all()), f"{name} must be strictly positive")
    return array


def _geometry(k: int, chunk_widths: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    _require(isinstance(k, (int, np.integer)) and not isinstance(k, bool),
             "K must be an integer")
    k = int(k)
    _require(k > 0 and k % 32 == 0, f"K={k} must be positive and divisible by 32")
    raw_widths = tuple(chunk_widths)
    _require(all(isinstance(width, (int, np.integer)) and not isinstance(width, bool)
                 for width in raw_widths),
             "every chunk width must be an integer")
    widths = tuple(int(width) for width in raw_widths)
    _require(bool(widths), "chunk_widths must not be empty")
    _require(all(width > 0 for width in widths),
             "every chunk width must be positive")
    return sum(widths), widths


def classify_record_tail(record_tail: object) -> RecordFamily:
    """Recognize and validate the preserved bytes 8:16 of channel records."""

    tail = np.asarray(record_tail)
    _require(tail.ndim == 2 and tail.shape[1] == 8,
             f"record_tail shape {tail.shape} != (N, 8)")
    _require(tail.shape[0] > 0, "record_tail must contain at least one channel")
    _require(tail.dtype.kind in "iu", "record_tail must have an integer dtype")
    wide_tail = tail.astype(np.int64)
    _require(bool(((wide_tail >= 0) & (wide_tail <= 0xFF)).all()),
             "record_tail contains a value outside u8")
    tail = wide_tail.astype(np.uint8)

    u32 = np.ascontiguousarray(tail).view("<u4").reshape(-1, 2)
    if bool((u32[:, 0] == 0).all() and (u32[:, 1] == RECORD_MARKER).all()):
        return RecordFamily.SENTINEL

    f16_bits = np.ascontiguousarray(tail).view("<u2").reshape(-1, 4)
    f16 = f16_bits.view("<f2").astype(np.float64)
    duplicated = bool((f16_bits[:, 0] == f16_bits[:, 1]).all())
    constant = all(np.unique(f16_bits[:, column]).size == 1 for column in range(4))
    calibrated_interval = bool(
        np.isfinite(f16).all()
        and (f16[:, 2] < 0).all()
        and (f16[:, 3] > 0).all()
        and (f16[:, 2] < f16[:, 3]).all())
    if duplicated and constant and calibrated_interval:
        return RecordFamily.EXTENDED

    raise ContractError("record tail matches neither sentinel nor extended family")


def fp16_bits_to_values(bits: object) -> np.ndarray:
    """Decode u16 values as little-endian IEEE fp16 bit patterns."""

    array = np.asarray(bits)
    _require(array.ndim == 1, f"requant_bits must be 1-D, got {array.shape}")
    _require(array.dtype.kind in "iu", "requant_bits must have an integer dtype")
    wide = array.astype(np.int64)
    _require(bool(((wide >= 0) & (wide <= 0xFFFF)).all()),
             "requant_bits contains a value outside u16")
    return wide.astype("<u2").view(np.float16).astype(np.float64)


def fp16_values_to_bits(values: object) -> np.ndarray:
    """Round finite values to fp16 and return their little-endian u16 bits."""

    array = np.asarray(values, dtype=np.float64)
    _require(array.ndim == 1, f"requant values must be 1-D, got {array.shape}")
    _require(bool(np.isfinite(array).all()), "requant values contain non-finite values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        fp16 = array.astype(np.float16)
    _require(bool(np.isfinite(fp16.astype(np.float64)).all()),
             "requant rescale overflows fp16")
    return np.ascontiguousarray(fp16).view("<u2")


def encode_plut_words(plut: object) -> tuple[int, int]:
    """Serialize 16 signed int8 PLUT entries into two little-endian u64 words."""

    entries = _integer_array(plut, name="plut", shape=(PLUT_ENTRIES,)).astype(np.int64)
    _require(bool(((entries >= -128) & (entries <= 127)).all()),
             "plut entries must fit signed int8")
    words = struct.unpack("<QQ", entries.astype(np.int8).tobytes())
    _require(words[0] != 0 and words[1] != 0,
             "a zero PLUT word is forbidden for the u4i Cube path")
    return int(words[0]), int(words[1])


def decode_plut_words(words: Sequence[int]) -> np.ndarray:
    """Decode two little-endian u64 words to a signed-int8 PLUT."""

    _require(len(words) == 2, f"expected two PLUT words, got {len(words)}")
    normalized = []
    for index, word in enumerate(words):
        _require(isinstance(word, (int, np.integer)) and not isinstance(word, bool),
                 f"PLUT word {index} is not an integer")
        value = int(word)
        _require(0 <= value <= 0xFFFFFFFFFFFFFFFF,
                 f"PLUT word {index} is outside u64")
        _require(value != 0, f"PLUT word {index} is zero")
        normalized.append(value)
    return np.frombuffer(struct.pack("<QQ", *normalized), dtype=np.int8).copy()


def pack_tile32(codes: object) -> bytes:
    """Pack a K-by-W u4 code matrix in the qualified tile32 layout."""

    array = np.asarray(codes)
    _require(array.ndim == 2, f"codes must be 2-D, got {array.shape}")
    k, width = array.shape
    _require(k > 0 and k % 32 == 0, f"K={k} must be positive and divisible by 32")
    _require(width > 0, "codes must contain at least one output channel")
    _require(array.dtype.kind in "iu", "codes must have an integer dtype")
    wide = array.astype(np.int64)
    _require(bool(((wide >= 0) & (wide <= 15)).all()), "codes must fit unsigned u4")
    u4 = wide.astype(np.uint8)
    packed = u4[0::2, :] | (u4[1::2, :] << 4)
    tiled = packed.reshape(k // 32, 16, width).transpose(0, 2, 1)
    return np.ascontiguousarray(tiled).tobytes()


def unpack_tile32(payload: bytes | bytearray | memoryview, *, k: int,
                  width: int) -> np.ndarray:
    """Inverse of :func:`pack_tile32`, returning a K-by-W uint8 matrix."""

    _require(isinstance(k, (int, np.integer)) and k > 0 and int(k) % 32 == 0,
             f"K={k} must be positive and divisible by 32")
    _require(isinstance(width, (int, np.integer)) and width > 0,
             f"width={width} must be positive")
    k, width = int(k), int(width)
    raw = bytes(payload)
    expected = width * (k // 2)
    _require(len(raw) == expected,
             f"tile32 payload length {len(raw)} != width*(K/2) {expected}")
    tiled = np.frombuffer(raw, dtype=np.uint8).reshape(k // 32, width, 16)
    pairs = tiled.transpose(0, 2, 1).reshape(k // 2, width)
    codes = np.empty((k, width), dtype=np.uint8)
    codes[0::2, :] = pairs & 0x0F
    codes[1::2, :] = pairs >> 4
    return codes


def derive_input_zero_point(compensation: object, weights: object) -> int:
    """Recover and integer-exactly verify the W8 input zero point."""

    matrix = np.asarray(weights)
    _require(matrix.ndim == 2 and matrix.dtype.kind in "iu",
             "weights must be a 2-D integer matrix")
    n = matrix.shape[1]
    comp = _integer_array(compensation, name="compensation", shape=(n,)).astype(np.int64)
    sums = matrix.astype(np.int64).sum(axis=0)
    nonzero = sums != 0
    _require(bool(nonzero.any()), "all weight column sums are zero")
    ratios = -comp[nonzero].astype(np.float64) / sums[nonzero].astype(np.float64)
    zp = int(round(float(np.median(ratios))))
    _require(bool((comp == -zp * sums).all()),
             "compensation does not satisfy -input_zp*column_sum exactly")
    return zp


def _decode_records(raw: bytes, *, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records = np.frombuffer(raw, dtype=np.uint8, count=RECORD_BYTES * width)
    records = records.reshape(width, RECORD_BYTES)
    compensation = np.ascontiguousarray(records[:, :4]).view("<i4").reshape(width)
    requant = np.ascontiguousarray(records[:, 4:6]).view("<u2").reshape(width)
    duplicate = np.ascontiguousarray(records[:, 6:8]).view("<u2").reshape(width)
    _require(bool((requant == duplicate).all()), "requant u16 field is not duplicated")
    return compensation.copy(), requant.copy(), records[:, 8:16].copy()


def decode_w8_row(parameter: bytes | bytearray | memoryview, *, k: int,
                  chunk_widths: Sequence[int],
                  descriptors: Sequence[ChunkDescriptor]) -> DecodedRow:
    """Decode a W8 row from a parameter-head byte string and typed descriptors."""

    n, widths = _geometry(k, chunk_widths)
    _require(len(descriptors) == len(widths),
             "descriptor count does not match chunk width count")
    raw = memoryview(parameter).cast("B")
    compensation = np.empty(n, dtype=np.int32)
    requant = np.empty(n, dtype=np.uint16)
    tail = np.empty((n, 8), dtype=np.uint8)
    weights = np.empty((int(k), n), dtype=np.int8)
    channel = 0
    for index, (descriptor, width) in enumerate(zip(descriptors, widths)):
        _require(isinstance(descriptor, ChunkDescriptor),
                 f"descriptor {index} is not a ChunkDescriptor")
        _require(isinstance(descriptor.src, (int, np.integer))
                 and not isinstance(descriptor.src, bool)
                 and isinstance(descriptor.length, (int, np.integer))
                 and not isinstance(descriptor.length, bool),
                 f"descriptor {index} fields must be integers")
        expected = width * (RECORD_BYTES + int(k))
        _require(descriptor.length == expected,
                 f"W8 chunk {index} length {descriptor.length} != {expected}")
        _require(descriptor.src >= 0 and descriptor.src + descriptor.length <= len(raw),
                 f"W8 chunk {index} lies outside parameter bytes")
        chunk = raw[descriptor.src:descriptor.src + descriptor.length]
        comp, rq, chunk_tail = _decode_records(chunk, width=width)
        weight_bytes = chunk[RECORD_BYTES * width:]
        matrix = np.frombuffer(weight_bytes, dtype=np.int8)
        matrix = matrix.reshape(int(k) // 16, width, 16).transpose(0, 2, 1)
        sl = slice(channel, channel + width)
        compensation[sl], requant[sl], tail[sl] = comp, rq, chunk_tail
        weights[:, sl] = matrix.reshape(int(k), width)
        channel += width
    family = classify_record_tail(tail)
    return DecodedRow(int(k), n, widths, compensation, requant, tail, weights, family)


def decode_u4i_row(payload: bytes | bytearray | memoryview, *, k: int,
                   chunk_widths: Sequence[int]) -> DecodedRow:
    """Decode one contiguous u4i row payload and reject trailing bytes."""

    n, widths = _geometry(k, chunk_widths)
    expected_total = sum(width * (RECORD_BYTES + int(k) // 2) for width in widths)
    raw = bytes(payload)
    _require(len(raw) == expected_total,
             f"u4i payload length {len(raw)} != {expected_total}")
    compensation = np.empty(n, dtype=np.int32)
    requant = np.empty(n, dtype=np.uint16)
    tail = np.empty((n, 8), dtype=np.uint8)
    codes = np.empty((int(k), n), dtype=np.uint8)
    offset = channel = 0
    for width in widths:
        chunk_length = width * (RECORD_BYTES + int(k) // 2)
        chunk = raw[offset:offset + chunk_length]
        comp, rq, chunk_tail = _decode_records(chunk, width=width)
        packed = chunk[RECORD_BYTES * width:]
        sl = slice(channel, channel + width)
        compensation[sl], requant[sl], tail[sl] = comp, rq, chunk_tail
        codes[:, sl] = unpack_tile32(packed, k=int(k), width=width)
        offset += chunk_length
        channel += width
    family = classify_record_tail(tail)
    return DecodedRow(int(k), n, widths, compensation, requant, tail, codes, family)


def rechunk_u4i_row(row: DecodedRow, *, chunk_widths: Sequence[int]) -> RechunkedU4IRow:
    """Serialize an already-qualified u4i row under a new chunk partition.

    Rechunking is purely physical: channel order, codes, compensation, duplicated
    requant fields and record tails are all preserved byte-for-byte.  This is the
    safe operation when a shape-preserving graph edit changes the mapper's Cube
    output-channel tiling without changing the semantic weight tensor.
    """

    _require(isinstance(row, DecodedRow), "row must be a DecodedRow")
    n, widths = _geometry(row.k, chunk_widths)
    _require(n == row.n, f"target chunk widths sum to {n}, expected N={row.n}")
    compensation = _integer_array(
        row.compensation, name="compensation", shape=(row.n,)).astype(np.int64)
    _require(bool(((compensation >= -(2 ** 31))
                   & (compensation < 2 ** 31)).all()),
             "compensation must fit signed int32")
    requant = _integer_array(
        row.requant_bits, name="requant_bits", shape=(row.n,)).astype(np.int64)
    _require(bool(((requant >= 0) & (requant <= 0xFFFF)).all()),
             "requant_bits must fit u16")
    tail = np.asarray(row.record_tail)
    _require(tail.shape == (row.n, 8),
             f"record_tail shape {tail.shape} != ({row.n}, 8)")
    _require(tail.dtype.kind in "iu", "record_tail must have an integer dtype")
    wide_tail = tail.astype(np.int64)
    _require(bool(((wide_tail >= 0) & (wide_tail <= 0xFF)).all()),
             "record_tail contains a value outside u8")
    tail = np.ascontiguousarray(wide_tail.astype(np.uint8))
    _require(classify_record_tail(tail) is row.family,
             "record family drifted after decode")
    codes = _integer_array(
        row.values, name="codes", shape=(row.k, row.n)).astype(np.int64)
    _require(bool(((codes >= 0) & (codes <= 15)).all()),
             "decoded u4i codes must fit unsigned u4")

    payload = bytearray()
    offsets: list[int] = []
    lengths: list[int] = []
    channel = 0
    for width in widths:
        offsets.append(len(payload))
        sl = slice(channel, channel + width)
        records = np.zeros((width, RECORD_BYTES), dtype=np.uint8)
        records[:, :4] = (
            compensation[sl].astype("<i4").view(np.uint8).reshape(width, 4))
        rq = requant[sl].astype("<u2").view(np.uint8).reshape(width, 2)
        records[:, 4:6] = rq
        records[:, 6:8] = rq
        records[:, 8:16] = tail[sl]
        payload.extend(records.tobytes())
        payload.extend(pack_tile32(codes[:, sl]))
        length = width * (RECORD_BYTES + row.k // 2)
        lengths.append(length)
        _require(len(payload) - offsets[-1] == length,
                 "internal rechunked u4i length mismatch")
        channel += width

    result = RechunkedU4IRow(bytes(payload), tuple(offsets), tuple(lengths))
    replay = decode_u4i_row(result.payload, k=row.k, chunk_widths=widths)
    for name in ("compensation", "requant_bits", "record_tail", "values"):
        _require(bool(np.array_equal(getattr(replay, name), getattr(row, name))),
                 f"rechunk replay changed {name}")
    _require(replay.family is row.family, "rechunk replay changed record family")
    return result


def pack_u4i_row(*, codes: object, plut: object, input_zero_point: int,
                  original_requant_bits: object, b_scale: object,
                  original_scale: object, record_tail: object,
                  chunk_widths: Sequence[int]) -> PackedU4IRow:
    """Build a contiguous, descriptor-ready A16W4/u4i row payload."""

    code_array = np.asarray(codes)
    _require(code_array.ndim == 2, f"codes must be 2-D, got {code_array.shape}")
    k = code_array.shape[0]
    n, widths = _geometry(k, chunk_widths)
    code_array = _integer_array(code_array, name="codes", shape=(k, n)).astype(np.int64)
    _require(bool(((code_array >= 0) & (code_array <= 15)).all()),
             "codes must fit unsigned u4")

    _require(isinstance(input_zero_point, (int, np.integer))
             and not isinstance(input_zero_point, bool),
             "input_zero_point must be an integer")
    input_zero_point = int(input_zero_point)
    _require(-(2 ** 31) <= input_zero_point < 2 ** 31,
             "input_zero_point must fit signed int32")

    plut_entries = _integer_array(plut, name="plut", shape=(PLUT_ENTRIES,)).astype(np.int64)
    plut_words = encode_plut_words(plut_entries)
    rq_bits = _integer_array(original_requant_bits, name="original_requant_bits",
                             shape=(n,)).astype(np.int64)
    _require(bool(((rq_bits >= 0) & (rq_bits <= 0xFFFF)).all()),
             "original_requant_bits must fit u16")
    old_requant = fp16_bits_to_values(rq_bits)
    _require(bool(np.isfinite(old_requant).all() and (old_requant > 0).all()),
             "original requant fp16 values must be finite and strictly positive")
    b = _float_vector(b_scale, name="b_scale", n=n)
    scale = _float_vector(original_scale, name="original_scale", n=n)
    new_bits = fp16_values_to_bits(old_requant * (b / scale))
    new_values = fp16_bits_to_values(new_bits)
    _require(bool((new_bits != 0).all() and (new_values > 0).all()),
             "requant rescale underflows fp16 or becomes non-positive")

    tail = np.asarray(record_tail)
    _require(tail.shape == (n, 8), f"record_tail shape {tail.shape} != ({n}, 8)")
    _require(tail.dtype.kind in "iu", "record_tail must have an integer dtype")
    wide_tail = tail.astype(np.int64)
    _require(bool(((wide_tail >= 0) & (wide_tail <= 0xFF)).all()),
             "record_tail contains a value outside u8")
    tail = np.ascontiguousarray(wide_tail.astype(np.uint8))
    family = classify_record_tail(tail)

    expanded = plut_entries[code_array]
    compensation64 = -input_zero_point * expanded.sum(axis=0, dtype=np.int64)
    _require(bool(((compensation64 >= -(2 ** 31))
                   & (compensation64 < 2 ** 31)).all()),
             "rebaked compensation overflows signed int32")
    compensation = compensation64.astype(np.int32)

    payload = bytearray()
    chunk_offsets: list[int] = []
    chunk_lengths: list[int] = []
    channel = 0
    for width in widths:
        chunk_offsets.append(len(payload))
        records = np.zeros((width, RECORD_BYTES), dtype=np.uint8)
        sl = slice(channel, channel + width)
        records[:, :4] = compensation[sl].astype("<i4").view(np.uint8).reshape(width, 4)
        rq_le = new_bits[sl].astype("<u2").view(np.uint8).reshape(width, 2)
        records[:, 4:6] = rq_le
        records[:, 6:8] = rq_le
        records[:, 8:16] = tail[sl]
        payload.extend(records.tobytes())
        payload.extend(pack_tile32(code_array[:, sl]))
        length = width * (RECORD_BYTES + k // 2)
        chunk_lengths.append(length)
        _require(len(payload) - chunk_offsets[-1] == length,
                 "internal u4i chunk length mismatch")
        channel += width

    return PackedU4IRow(
        payload=bytes(payload),
        chunk_offsets=tuple(chunk_offsets),
        chunk_lengths=tuple(chunk_lengths),
        compensation=compensation.copy(),
        requant_bits=new_bits.copy(),
        family=family,
        plut_words=plut_words,
    )
