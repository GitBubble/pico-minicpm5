#!/usr/bin/env python3
"""Paged KV Pool, Block-Hashed Multi-Turn Prefix Cache, and O(1) Attention-Sink Eviction.

Designed for SS928V100 (EulerPi-A) running `decode_paged16k.om` on Python 3.10 stdlib (zero numpy).

Physical MMZ Pool Layout (PageSize = 1023 past + 1 cur = 1024 tokens):
  k_pool (8192 + max_pages * 12,574,720 B):
    [0..272)                              : page_ctrl = u32 active_pages, u32 page_stride_24, u32 page_table[0..63]
    [4096..8192)                          : hist_mask = FP32[1024] (1023 * 0.0 + 1 * -64.0)
    [8192 + pid * 12,574,720 + c*261,888] : channel c = layer*2 + head, 1023 slots x 128 FP16 (256 B/slot)
  v_pool (max_pages * 12,574,720 B):
    [pid * 12,574,720 + c*261,888]        : channel c = layer*2 + head, 1023 slots x 128 FP16 (256 B/slot)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ctypes
import hashlib
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .board_acl_paged import MmzBuffer, SvpAclRuntime
    from .fast_spec_loader import get_fast_spec
except ImportError:
    from board_acl_paged import MmzBuffer, SvpAclRuntime
    from fast_spec_loader import get_fast_spec

LAYERS = 24
KV_HEADS = 2
CHANNELS = LAYERS * KV_HEADS          # 48
HEAD_DIM = 128
PAGE_SLOTS = 1023
SLOT_BYTES = HEAD_DIM * 2             # 256 B (128 FP16)
CH_STRIDE_BYTES = PAGE_SLOTS * SLOT_BYTES          # 261,888 B
LAYER_KV_BYTES = KV_HEADS * CH_STRIDE_BYTES        # 523,776 B
PAGE_STRIDE_24 = 12_574_720                        # 24 * 523,776 aligned to 4096 B
K_POOL_HDR_BYTES = 8192
MAX_PAGE_TABLE_LEN = 64
MASK_NEG = -64.0

_UNPACK_6144_F32 = struct.Struct("<6144f").unpack
_PACK_6144_F16 = struct.Struct("<6144e").pack
_PACK_PAGE_CTRL = struct.Struct("<2I64I").pack
_PACK_U32 = struct.Struct("<I").pack
_ZERO_HASH = b"\x00" * 32


def compute_page_hash(parent_hash: bytes, page_token_ids: Sequence[int]) -> bytes:
    """Compute chained SHA-256 block hash for a sealed full page (1023 tokens)."""
    assert len(page_token_ids) == PAGE_SLOTS
    h = hashlib.sha256()
    h.update(parent_hash)
    h.update(struct.pack(f"<{PAGE_SLOTS}I", *page_token_ids))
    return h.digest()


@dataclass
class PhysicalPage:
    pid: int
    refcount: int = 0
    sealed: bool = False
    block_hash: Optional[bytes] = None
    last_used_seq: int = 0
    token_count: int = 0


@dataclass
class PagedSession:
    session_id: str
    page_table: List[int] = field(default_factory=list)       # logical -> physical page IDs
    page_hashes: List[bytes] = field(default_factory=list)    # hashes of sealed full pages (len == len(page_table)-1 if tail open)
    tail_len: int = 0                                         # valid tokens written into page_table[-1] (0..1023)
    next_pos: int = 0                                         # monotonically increasing absolute RoPE position
    resident_tokens: List[int] = field(default_factory=list)  # logical token IDs currently represented in page_table
    messages: List[dict] = field(default_factory=list)
    rendered_prefix_len: int = 0                              # number of tokens already prefilled into KV
    last_hidden_c4: Optional[bytes] = None                    # hidden state after last processed token
    total_evicted_pages: int = 0
    prefix_cache_page_hits: int = 0
    prefix_cache_tok_hits: int = 0
    tail_reuse_tok_hits: int = 0

    @property
    def active_pages(self) -> int:
        return len(self.page_table)

    @property
    def active_tokens(self) -> int:
        if not self.page_table:
            return 0
        return (len(self.page_table) - 1) * PAGE_SLOTS + self.tail_len


class PagedKVPool:
    """Contiguous MMZ Paged KV Pool with Automatic Block-Hashed Prefix Caching & O(1) Eviction."""

    def __init__(self, runtime: SvpAclRuntime, max_pages: int = 24):
        assert 1 <= max_pages <= MAX_PAGE_TABLE_LEN, f"max_pages must be in 1..{MAX_PAGE_TABLE_LEN}"
        self.runtime = runtime
        self.max_pages = max_pages
        self.k_pool: MmzBuffer = runtime.alloc(K_POOL_HDR_BYTES + max_pages * PAGE_STRIDE_24, zero=False)
        self.v_pool: MmzBuffer = runtime.alloc(max_pages * PAGE_STRIDE_24, zero=False)

        # Initialize constant hist_mask at k_pool[4096..8192): 1023 valid past tokens + slot 1023 masked out
        hist_mask = struct.pack("<1024f", *([0.0] * PAGE_SLOTS + [MASK_NEG]))
        self.k_pool.write(4096, hist_mask)

        self.pages: List[PhysicalPage] = [PhysicalPage(pid=i) for i in range(max_pages)]
        # Allocate from high-to-low or low-to-high; pop() returns next free pid
        self.free_pids: List[int] = list(reversed(range(max_pages)))
        self.hash_to_pid: Dict[bytes, int] = {}
        self._use_clock: int = 0
        self._last_ctrl_key: Optional[Tuple[int, ...]] = None

    @property
    def total_mmz_mb(self) -> float:
        return (self.k_pool.size + self.v_pool.size) / (1024.0 * 1024.0)

    def _tick(self) -> int:
        self._use_clock += 1
        return self._use_clock

    def alloc_page(self) -> int:
        """Allocate a writable physical page; evicts LRU unreferenced prefix-cache page if needed."""
        if self.free_pids:
            pid = self.free_pids.pop()
            pg = self.pages[pid]
            pg.refcount = 1
            pg.sealed = False
            pg.block_hash = None
            pg.token_count = 0
            pg.last_used_seq = self._tick()
            return pid

        # Evict least-recently-used unreferenced cached page (refcount == 0)
        victim: Optional[PhysicalPage] = None
        for pg in self.pages:
            if pg.refcount == 0:
                if victim is None or pg.last_used_seq < victim.last_used_seq:
                    victim = pg
        if victim is None:
            raise RuntimeError(
                f"PagedKVPool OOM: all {self.max_pages} physical pages are actively referenced!"
            )
        if victim.block_hash is not None and self.hash_to_pid.get(victim.block_hash) == victim.pid:
            del self.hash_to_pid[victim.block_hash]
        victim.refcount = 1
        victim.sealed = False
        victim.block_hash = None
        victim.token_count = 0
        victim.last_used_seq = self._tick()
        return victim.pid

    def retain_page(self, pid: int):
        pg = self.pages[pid]
        pg.refcount += 1
        pg.last_used_seq = self._tick()

    def release_page(self, pid: int):
        pg = self.pages[pid]
        assert pg.refcount > 0, f"Double release on pid={pid}"
        pg.refcount -= 1
        pg.last_used_seq = self._tick()
        # If page is NOT sealed/cached in hash_to_pid, immediately return to free list!
        if pg.refcount == 0 and not (pg.sealed and pg.block_hash in self.hash_to_pid):
            pg.sealed = False
            pg.block_hash = None
            pg.token_count = 0
            self.free_pids.append(pid)

    def seal_page(self, pid: int, parent_hash: bytes, page_tokens: Sequence[int]) -> Tuple[int, bytes, bool]:
        """Seal a full 1023-token page and register it in the block-hashed Prefix Cache.

        If an identical block_hash already exists in cache, deduplicates by retaining the existing
        cached physical page and releasing `pid`! Returns (canonical_pid, block_hash, deduplicated).
        """
        bhash = compute_page_hash(parent_hash, page_tokens)
        existing = self.hash_to_pid.get(bhash)
        if existing is not None and existing != pid:
            self.retain_page(existing)
            self.release_page(pid)
            return existing, bhash, True
        pg = self.pages[pid]
        pg.sealed = True
        pg.block_hash = bhash
        pg.token_count = PAGE_SLOTS
        pg.last_used_seq = self._tick()
        self.hash_to_pid[bhash] = pid
        return pid, bhash, False

    def lookup_cached_page(self, bhash: bytes) -> Optional[int]:
        pid = self.hash_to_pid.get(bhash)
        if pid is not None:
            self.retain_page(pid)
        return pid

    def match_prefix_pages(self, token_ids: Sequence[int]) -> Tuple[List[int], List[bytes], int]:
        """Match as many full sealed 1023-token pages as possible from the Prefix Cache in O(1)/page.

        Always leaves at least 1 token unconsumed (so the final prompt token executes and produces logits).
        Returns (matched_pids, matched_hashes, matched_tokens).
        """
        matched_pids: List[int] = []
        matched_hashes: List[bytes] = []
        parent = _ZERO_HASH
        max_full = (len(token_ids) - 1) // PAGE_SLOTS
        for p in range(max_full):
            chunk = token_ids[p * PAGE_SLOTS : (p + 1) * PAGE_SLOTS]
            bhash = compute_page_hash(parent, chunk)
            pid = self.lookup_cached_page(bhash)
            if pid is None:
                break
            matched_pids.append(pid)
            matched_hashes.append(bhash)
            parent = bhash
        return matched_pids, matched_hashes, len(matched_pids) * PAGE_SLOTS

    def copy_page_kv(self, src_pid: int, dst_pid: int, valid_slots: int = PAGE_SLOTS):
        """Copy valid KV slots from src_pid to dst_pid (guards against copying uninitialized slots!)."""
        if valid_slots <= 0:
            return
        src_pg = self.pages[src_pid]
        if valid_slots > src_pg.token_count and not src_pg.sealed:
            raise ValueError(
                f"Refusing to copy {valid_slots} slots from unsealed page pid={src_pid} "
                f"with only {src_pg.token_count} initialized slots!"
            )
        k_src = K_POOL_HDR_BYTES + src_pid * PAGE_STRIDE_24
        k_dst = K_POOL_HDR_BYTES + dst_pid * PAGE_STRIDE_24
        v_src = src_pid * PAGE_STRIDE_24
        v_dst = dst_pid * PAGE_STRIDE_24
        if valid_slots == PAGE_SLOTS:
            n = LAYERS * LAYER_KV_BYTES
            self.k_pool.mv[k_dst : k_dst + n] = self.k_pool.mv[k_src : k_src + n]
            self.v_pool.mv[v_dst : v_dst + n] = self.v_pool.mv[v_src : v_src + n]
        else:
            row_n = valid_slots * SLOT_BYTES
            for c in range(CHANNELS):
                off = c * CH_STRIDE_BYTES
                self.k_pool.mv[k_dst + off : k_dst + off + row_n] = self.k_pool.mv[k_src + off : k_src + off + row_n]
                self.v_pool.mv[v_dst + off : v_dst + off + row_n] = self.v_pool.mv[v_src + off : v_src + off + row_n]

    def scatter_token_kv(self, pid: int, slot: int, k_cur_f32: bytes, v_cur_f32: bytes):
        """Scatter 1 token's 24-layer K/V FP32 outputs directly into MMZ k_pool & v_pool as FP16."""
        assert 0 <= slot < PAGE_SLOTS
        k_f16 = _PACK_6144_F16(*_UNPACK_6144_F32(k_cur_f32))
        v_f16 = _PACK_6144_F16(*_UNPACK_6144_F32(v_cur_f32))
        k_mv_src = memoryview(k_f16)
        v_mv_src = memoryview(v_f16)
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_24 + slot * SLOT_BYTES
        v_base = pid * PAGE_STRIDE_24 + slot * SLOT_BYTES
        for c in range(CHANNELS):
            s0 = c * SLOT_BYTES
            s1 = s0 + SLOT_BYTES
            d_off = c * CH_STRIDE_BYTES
            k_mv_dst[k_base + d_off : k_base + d_off + SLOT_BYTES] = k_mv_src[s0:s1]
            v_mv_dst[v_base + d_off : v_base + d_off + SLOT_BYTES] = v_mv_src[s0:s1]
        self.pages[pid].token_count = max(self.pages[pid].token_count, slot + 1)
        self.pages[pid].last_used_seq = self._tick()

    def scatter_chunk_kv_fp16(
        self,
        pid: int,
        start_slot: int,
        k_chunk_fp16_mv: memoryview,
        v_chunk_fp16_mv: memoryview,
        n_toks: int = 16,
    ):
        """Zero-conversion raw IEEE-754 FP16 scatter for Batch-N prefill outputs ([48, n_toks, 128] FP16)."""
        assert 0 <= start_slot and start_slot + n_toks <= PAGE_SLOTS
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_24 + start_slot * SLOT_BYTES
        v_base = pid * PAGE_STRIDE_24 + start_slot * SLOT_BYTES
        chunk_bytes = n_toks * SLOT_BYTES
        for c in range(CHANNELS):
            s0 = c * chunk_bytes
            d0 = c * CH_STRIDE_BYTES
            k_mv_dst[k_base + d0 : k_base + d0 + chunk_bytes] = k_chunk_fp16_mv[s0 : s0 + chunk_bytes]
            v_mv_dst[v_base + d0 : v_base + d0 + chunk_bytes] = v_chunk_fp16_mv[s0 : s0 + chunk_bytes]
        self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_toks)
        self.pages[pid].last_used_seq = self._tick()

    def set_tail_len(self, tail_len: int):
        """Write u32 tail_len into k_pool[272..276) for Batch-16 paged prefill tail-slot scatter."""
        self.k_pool.write(272, _PACK_U32(tail_len))

    def activate_page_table(self, page_table: Sequence[int]) -> float:
        """Write 272-byte page_ctrl header into k_pool[0..272) for O(1) session switch / page update."""
        t0 = time.perf_counter()
        n = len(page_table)
        assert 1 <= n <= MAX_PAGE_TABLE_LEN, f"Invalid active_pages={n}"
        key = tuple(page_table)
        if key != self._last_ctrl_key:
            padded = list(page_table) + [0] * (MAX_PAGE_TABLE_LEN - n)
            ctrl = _PACK_PAGE_CTRL(n, PAGE_STRIDE_24, *padded)
            self.k_pool.write(0, ctrl)
            self._last_ctrl_key = key
        return (time.perf_counter() - t0) * 1000.0

    def evict_session_sliding_window(self, session: PagedSession, max_active_pages: int, sink_pages: int = 1) -> int:
        """Attention-Sink + Sliding-Window O(1) page eviction (ZERO KV memory copy!).

        Pins the first `sink_pages` pages (default 1 = Page 0 with BOS attention sink + system prompt),
        and drops the oldest middle pages from `session.page_table` until len(page_table) <= max_active_pages.
        Returns the number of evicted pages.
        """
        assert max_active_pages >= sink_pages + 1
        evicted = 0
        while len(session.page_table) > max_active_pages:
            drop_idx = sink_pages
            drop_pid = session.page_table.pop(drop_idx)
            if drop_idx < len(session.page_hashes):
                session.page_hashes.pop(drop_idx)
            self.release_page(drop_pid)
            evicted += 1
            session.total_evicted_pages += 1
        return evicted

    def release_session(self, session: PagedSession):
        """Release all page references held by a session (sealed pages stay in Prefix Cache until LRU evicted!)."""
        for pid in session.page_table:
            self.release_page(pid)
        session.page_table.clear()
        session.page_hashes.clear()
        session.tail_len = 0
        session.resident_tokens.clear()
        session.last_hidden_c4 = None

    def stats(self) -> dict:
        active = sum(1 for pg in self.pages if pg.refcount > 0)
        cached_idle = sum(1 for pg in self.pages if pg.refcount == 0 and pg.sealed)
        free = len(self.free_pids)
        return {
            "max_pages": self.max_pages,
            "active_pages_in_use": active,
            "cached_prefix_idle_pages": cached_idle,
            "free_pages": free,
            "prefix_cache_entries": len(self.hash_to_pid),
            "pool_mmz_mb": round(self.total_mmz_mb, 2),
        }

    def free(self):
        self.k_pool.free()
        self.v_pool.free()


# ============================================================================
# Phase-3 Native-S8 Paged KV Pool (HALF MMZ: 11.99 MB / 1K page -> 32K in 384 MB!)
# ============================================================================

SLOT_BYTES_S8 = HEAD_DIM                               # 128 B (128 S8)
CH_STRIDE_BYTES_S8 = PAGE_SLOTS * SLOT_BYTES_S8        # 130,944 B
LAYER_KV_BYTES_S8 = KV_HEADS * CH_STRIDE_BYTES_S8      # 261,888 B
PAGE_STRIDE_24_S8 = ((LAYERS * LAYER_KV_BYTES_S8 + 4095) // 4096) * 4096  # 6,287,360 B


def quantize_f32_kv_to_s8(kv_f32_24576: bytes, scales_24: Sequence[float]) -> bytes:
    """Symmetric S8 quantization (zp=0, clamp=[-128, 127]) matching decode.om k_app/v_app g1/g2."""
    vals = _UNPACK_6144_F32(kv_f32_24576)
    out = bytearray(6144)
    for L in range(LAYERS):
        sc = scales_24[L]
        base = L * 256
        for i in range(256):
            q = int(round(vals[base + i] * sc))
            if q < -128:
                q = -128
            elif q > 127:
                q = 127
            out[base + i] = q & 0xFF
    return bytes(out)


class PagedKVPoolS8(PagedKVPool):
    """Native-S8 Contiguous MMZ Paged KV Pool (2x smaller MMZ, 2x less DDR KV traffic!).

    Fully inherits SHA-256 Automatic Prefix Caching, refcounting, LRU reuse, and O(1) Attention-Sink
    eviction from `PagedKVPool`, while storing native S8 `[24, 2, 1023, 128]` per page (`6,287,360 B`
    per K or V page -> `11.99 MiB` per 1,023-token page -> 32K tokens in `383.8 MiB`!).
    """

    def __init__(self, runtime: SvpAclRuntime, max_pages: int = 32):
        assert 1 <= max_pages <= MAX_PAGE_TABLE_LEN, f"max_pages must be in 1..{MAX_PAGE_TABLE_LEN}"
        self.runtime = runtime
        self.max_pages = max_pages
        self.k_pool: MmzBuffer = runtime.alloc(K_POOL_HDR_BYTES + max_pages * PAGE_STRIDE_24_S8, zero=False)
        self.v_pool: MmzBuffer = runtime.alloc(max_pages * PAGE_STRIDE_24_S8, zero=False)

        hist_mask = struct.pack("<1024f", *([0.0] * PAGE_SLOTS + [MASK_NEG]))
        self.k_pool.write(4096, hist_mask)

        self.pages: List[PhysicalPage] = [PhysicalPage(pid=i) for i in range(max_pages)]
        self.free_pids: List[int] = list(reversed(range(max_pages)))
        self.hash_to_pid: Dict[bytes, int] = {}
        self._use_clock: int = 0
        self._last_ctrl_key: Optional[Tuple[int, ...]] = None
        self._c_lib = get_fast_spec()
        self._c_path = (ctypes.c_int32 * 8)()

    def copy_page_kv(self, src_pid: int, dst_pid: int, valid_slots: int = PAGE_SLOTS):
        if valid_slots <= 0:
            return
        src_pg = self.pages[src_pid]
        if valid_slots > src_pg.token_count and not src_pg.sealed:
            raise ValueError(
                f"Refusing to copy {valid_slots} slots from unsealed page pid={src_pid} "
                f"with only {src_pg.token_count} initialized slots!"
            )
        if (
            self._c_lib is not None
            and hasattr(self._c_lib, "fast_copy_kv_24l")
            and self.k_pool.addr
            and self.v_pool.addr
        ):
            self._c_lib.fast_copy_kv_24l(self.k_pool.addr, self.v_pool.addr, src_pid, dst_pid, valid_slots)
            self.pages[dst_pid].token_count = max(self.pages[dst_pid].token_count, valid_slots)
            self.pages[dst_pid].last_used_seq = self._tick()
            return
        k_src = K_POOL_HDR_BYTES + src_pid * PAGE_STRIDE_24_S8
        k_dst = K_POOL_HDR_BYTES + dst_pid * PAGE_STRIDE_24_S8
        v_src = src_pid * PAGE_STRIDE_24_S8
        v_dst = dst_pid * PAGE_STRIDE_24_S8
        if valid_slots == PAGE_SLOTS:
            n = LAYERS * LAYER_KV_BYTES_S8
            self.k_pool.mv[k_dst : k_dst + n] = self.k_pool.mv[k_src : k_src + n]
            self.v_pool.mv[v_dst : v_dst + n] = self.v_pool.mv[v_src : v_src + n]
        else:
            row_n = valid_slots * SLOT_BYTES_S8
            for c in range(CHANNELS):
                off = c * CH_STRIDE_BYTES_S8
                self.k_pool.mv[k_dst + off : k_dst + off + row_n] = self.k_pool.mv[k_src + off : k_src + off + row_n]
                self.v_pool.mv[v_dst + off : v_dst + off + row_n] = self.v_pool.mv[v_src + off : v_src + off + row_n]
        self.pages[dst_pid].token_count = max(self.pages[dst_pid].token_count, valid_slots)
        self.pages[dst_pid].last_used_seq = self._tick()

    def scatter_token_kv_s8(self, pid: int, slot: int, k_cur_s8: bytes | memoryview, v_cur_s8: bytes | memoryview):
        """Zero-conversion Native-S8 scatter for 1 token (6,144 B = [48, 128] S8)."""
        assert 0 <= slot < PAGE_SLOTS
        k_mv_src = memoryview(k_cur_s8)
        v_mv_src = memoryview(v_cur_s8)
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_24_S8 + slot * SLOT_BYTES_S8
        v_base = pid * PAGE_STRIDE_24_S8 + slot * SLOT_BYTES_S8
        for c in range(CHANNELS):
            s0 = c * SLOT_BYTES_S8
            d0 = c * CH_STRIDE_BYTES_S8
            k_mv_dst[k_base + d0 : k_base + d0 + SLOT_BYTES_S8] = k_mv_src[s0 : s0 + SLOT_BYTES_S8]
            v_mv_dst[v_base + d0 : v_base + d0 + SLOT_BYTES_S8] = v_mv_src[s0 : s0 + SLOT_BYTES_S8]
        self.pages[pid].token_count = max(self.pages[pid].token_count, slot + 1)
        self.pages[pid].last_used_seq = self._tick()

    def scatter_chunk_kv_s8(
        self,
        pid: int,
        start_slot: int,
        k_chunk_s8_mv: memoryview,
        v_chunk_s8_mv: memoryview,
        stride_toks: int,
        accept_toks: Optional[int] = None,
        k_src_addr: int = 0,
        v_src_addr: int = 0,
    ):
        """Zero-conversion Native-S8 scatter for batched [48, stride_toks, 128] S8 outputs.

        Supports partial acceptance (`accept_toks <= stride_toks`) for speculative decoding
        (e.g. verify_b8 produces stride_toks=8, commits only accept_toks in 1..8) as well as
        full prefill_b32 chunks (stride_toks=32, accept_toks=32)!
        """
        n_copy = stride_toks if accept_toks is None else accept_toks
        assert 1 <= n_copy <= stride_toks
        assert 0 <= start_slot and start_slot + n_copy <= PAGE_SLOTS
        if (
            self._c_lib is not None
            and hasattr(self._c_lib, "fast_scatter_kv_24l_chunk")
            and k_src_addr
            and v_src_addr
            and self.k_pool.addr
            and self.v_pool.addr
        ):
            self._c_lib.fast_scatter_kv_24l_chunk(
                self.k_pool.addr, self.v_pool.addr, k_src_addr, v_src_addr,
                pid, start_slot, stride_toks, n_copy,
            )
            self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
            self.pages[pid].last_used_seq = self._tick()
            return
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_24_S8 + start_slot * SLOT_BYTES_S8
        v_base = pid * PAGE_STRIDE_24_S8 + start_slot * SLOT_BYTES_S8
        src_ch_stride = stride_toks * SLOT_BYTES_S8
        copy_bytes = n_copy * SLOT_BYTES_S8
        for c in range(CHANNELS):
            s0 = c * src_ch_stride
            d0 = c * CH_STRIDE_BYTES_S8
            k_mv_dst[k_base + d0 : k_base + d0 + copy_bytes] = k_chunk_s8_mv[s0 : s0 + copy_bytes]
            v_mv_dst[v_base + d0 : v_base + d0 + copy_bytes] = v_chunk_s8_mv[s0 : s0 + copy_bytes]
        self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
        self.pages[pid].last_used_seq = self._tick()

    def scatter_tree_path_kv_s8(
        self,
        pid: int,
        start_slot: int,
        k_chunk_s8_mv: memoryview,
        v_chunk_s8_mv: memoryview,
        stride_toks: int,
        path_slots: Sequence[int],
        k_src_addr: int = 0,
        v_src_addr: int = 0,
    ):
        """Commit an arbitrary winning tree path `path_slots` (e.g. [0, 2, 5]) contiguously into S8 KV pool.

        Uses C `fast_scatter_kv_24l_tree` when addresses are provided (`0.2 ms` vs `1.5 ms` Python!).
        """
        n_copy = len(path_slots)
        assert 1 <= n_copy <= stride_toks
        if self._c_lib is not None and k_src_addr and v_src_addr and stride_toks == 8:
            assert 0 <= start_slot and start_slot + n_copy <= PAGE_SLOTS
            cp = self._c_path
            for i in range(n_copy):
                cp[i] = path_slots[i]
            self._c_lib.fast_scatter_kv_24l_tree(
                self.k_pool.addr, self.v_pool.addr, k_src_addr, v_src_addr,
                pid, start_slot, cp, n_copy,
            )
            self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
            self.pages[pid].last_used_seq = self._tick()
            return
        if all(path_slots[i] == i for i in range(n_copy)):
            self.scatter_chunk_kv_s8(pid, start_slot, k_chunk_s8_mv, v_chunk_s8_mv, stride_toks, accept_toks=n_copy)
            return
        assert 0 <= start_slot and start_slot + n_copy <= PAGE_SLOTS
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_24_S8 + start_slot * SLOT_BYTES_S8
        v_base = pid * PAGE_STRIDE_24_S8 + start_slot * SLOT_BYTES_S8
        src_ch_stride = stride_toks * SLOT_BYTES_S8
        # Burst-read uncached MMZ output once into cached ARM RAM for fast non-contiguous gather!
        total_src = CHANNELS * src_ch_stride
        k_buf = bytes(k_chunk_s8_mv[0:total_src])
        v_buf = bytes(v_chunk_s8_mv[0:total_src])
        for c in range(CHANNELS):
            s_ch = c * src_ch_stride
            d_ch = c * CH_STRIDE_BYTES_S8
            for out_i, src_slot in enumerate(path_slots):
                s0 = s_ch + src_slot * SLOT_BYTES_S8
                d0 = d_ch + out_i * SLOT_BYTES_S8
                k_mv_dst[k_base + d0 : k_base + d0 + SLOT_BYTES_S8] = k_buf[s0 : s0 + SLOT_BYTES_S8]
                v_mv_dst[v_base + d0 : v_base + d0 + SLOT_BYTES_S8] = v_buf[s0 : s0 + SLOT_BYTES_S8]
        self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
        self.pages[pid].last_used_seq = self._tick()

    def activate_page_table(self, page_table: Sequence[int]) -> float:
        t0 = time.perf_counter()
        n = len(page_table)
        assert 1 <= n <= MAX_PAGE_TABLE_LEN, f"Invalid active_pages={n}"
        key = tuple(page_table)
        if key != self._last_ctrl_key:
            padded = list(page_table) + [0] * (MAX_PAGE_TABLE_LEN - n)
            ctrl = _PACK_PAGE_CTRL(n, PAGE_STRIDE_24_S8, *padded)
            self.k_pool.write(0, ctrl)
            self._last_ctrl_key = key
        return (time.perf_counter() - t0) * 1000.0


# ============================================================================
# Phase-5 1-Layer EAGLE-NPU Native-S8 Paged KV Pool (0.50 MB / 1K page -> 32K in 16 MB!)
# ============================================================================

PAGE_STRIDE_1L_S8 = ((LAYER_KV_BYTES_S8 + 4095) // 4096) * 4096  # 262,144 B (exact 256 KiB!)


class EaglePagedKVPoolS8(PagedKVPool):
    """Compact 1-Layer Native-S8 Paged KV Pool for `eagle_b8_s8_{w4,hybrid,w8}.om`.

    Each 1,023-token page takes ONLY 256 KiB K + 256 KiB V = 0.50 MiB total MMZ!
    16 pages (16K context) = 8.01 MiB; 32 pages (32K context) = 16.01 MiB.
    """

    def __init__(self, runtime: SvpAclRuntime, max_pages: int = 32):
        assert 1 <= max_pages <= MAX_PAGE_TABLE_LEN
        self.runtime = runtime
        self.max_pages = max_pages
        self.k_pool: MmzBuffer = runtime.alloc(K_POOL_HDR_BYTES + max_pages * PAGE_STRIDE_1L_S8, zero=False)
        self.v_pool: MmzBuffer = runtime.alloc(max_pages * PAGE_STRIDE_1L_S8, zero=False)

        hist_mask = struct.pack("<1024f", *([0.0] * PAGE_SLOTS + [MASK_NEG]))
        self.k_pool.write(4096, hist_mask)

        self.pages: List[PhysicalPage] = [PhysicalPage(pid=i) for i in range(max_pages)]
        self.free_pids: List[int] = list(reversed(range(max_pages)))
        self.hash_to_pid: Dict[bytes, int] = {}
        self._use_clock: int = 0
        self._last_ctrl_key: Optional[Tuple[int, ...]] = None
        self._c_lib = get_fast_spec()

    def copy_page_kv(self, src_pid: int, dst_pid: int, valid_slots: int = PAGE_SLOTS):
        """Copy `valid_slots` of 1-layer S8 KV from `src_pid` to `dst_pid` (C burst copy or Python fallback)."""
        if valid_slots <= 0:
            return
        src_pg = self.pages[src_pid]
        if valid_slots > src_pg.token_count and not src_pg.sealed:
            raise ValueError(
                f"Refusing to copy {valid_slots} slots from unsealed 1L EAGLE page pid={src_pid} "
                f"with only {src_pg.token_count} initialized slots!"
            )
        if (
            self._c_lib is not None
            and hasattr(self._c_lib, "fast_copy_kv_1l")
            and self.k_pool.addr
            and self.v_pool.addr
        ):
            self._c_lib.fast_copy_kv_1l(self.k_pool.addr, self.v_pool.addr, src_pid, dst_pid, valid_slots)
            self.pages[dst_pid].token_count = max(self.pages[dst_pid].token_count, valid_slots)
            self.pages[dst_pid].last_used_seq = self._tick()
            return
        k_src = K_POOL_HDR_BYTES + src_pid * PAGE_STRIDE_1L_S8
        k_dst = K_POOL_HDR_BYTES + dst_pid * PAGE_STRIDE_1L_S8
        v_src = src_pid * PAGE_STRIDE_1L_S8
        v_dst = dst_pid * PAGE_STRIDE_1L_S8
        if valid_slots == PAGE_SLOTS:
            n = LAYER_KV_BYTES_S8
            self.k_pool.mv[k_dst : k_dst + n] = self.k_pool.mv[k_src : k_src + n]
            self.v_pool.mv[v_dst : v_dst + n] = self.v_pool.mv[v_src : v_src + n]
        else:
            row_n = valid_slots * SLOT_BYTES_S8
            for kh in range(KV_HEADS):
                off = kh * CH_STRIDE_BYTES_S8
                self.k_pool.mv[k_dst + off : k_dst + off + row_n] = self.k_pool.mv[k_src + off : k_src + off + row_n]
                self.v_pool.mv[v_dst + off : v_dst + off + row_n] = self.v_pool.mv[v_src + off : v_src + off + row_n]
        self.pages[dst_pid].token_count = max(self.pages[dst_pid].token_count, valid_slots)
        self.pages[dst_pid].last_used_seq = self._tick()

    def scatter_chunk_kv_s8(
        self,
        pid: int,
        start_slot: int,
        k_chunk_s8_mv: memoryview,
        v_chunk_s8_mv: memoryview,
        stride_toks: int = 8,
        accept_toks: Optional[int] = None,
        update_count: bool = True,
        k_src_addr: int = 0,
        v_src_addr: int = 0,
    ):
        """Zero-conversion 1-layer S8 scatter ([2, stride_toks, 128] S8 -> tail page).

        Pass `update_count=False` for temporary EAGLE-2 speculative tree KV slots above `committed_tail_len`.
        """
        n_copy = stride_toks if accept_toks is None else accept_toks
        assert 1 <= n_copy <= stride_toks
        assert 0 <= start_slot and start_slot + n_copy <= PAGE_SLOTS
        if self._c_lib is not None and k_src_addr and v_src_addr:
            self._c_lib.fast_scatter_kv_1l(
                self.k_pool.addr, self.v_pool.addr, k_src_addr, v_src_addr,
                pid, start_slot, stride_toks, n_copy,
            )
            if update_count:
                self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
                self.pages[pid].last_used_seq = self._tick()
            return
        k_mv_dst = self.k_pool.mv
        v_mv_dst = self.v_pool.mv
        k_base = K_POOL_HDR_BYTES + pid * PAGE_STRIDE_1L_S8 + start_slot * SLOT_BYTES_S8
        v_base = pid * PAGE_STRIDE_1L_S8 + start_slot * SLOT_BYTES_S8
        src_ch_stride = stride_toks * SLOT_BYTES_S8
        copy_bytes = n_copy * SLOT_BYTES_S8
        for kh in range(KV_HEADS):
            s0 = kh * src_ch_stride
            d0 = kh * CH_STRIDE_BYTES_S8
            k_mv_dst[k_base + d0 : k_base + d0 + copy_bytes] = k_chunk_s8_mv[s0 : s0 + copy_bytes]
            v_mv_dst[v_base + d0 : v_base + d0 + copy_bytes] = v_chunk_s8_mv[s0 : s0 + copy_bytes]
        if update_count:
            self.pages[pid].token_count = max(self.pages[pid].token_count, start_slot + n_copy)
            self.pages[pid].last_used_seq = self._tick()

    def activate_page_table(self, page_table: Sequence[int]) -> float:
        t0 = time.perf_counter()
        n = len(page_table)
        assert 1 <= n <= MAX_PAGE_TABLE_LEN, f"Invalid active_pages={n}"
        key = tuple(page_table)
        if key != self._last_ctrl_key:
            padded = list(page_table) + [0] * (MAX_PAGE_TABLE_LEN - n)
            ctrl = _PACK_PAGE_CTRL(n, PAGE_STRIDE_1L_S8, *padded)
            self.k_pool.write(0, ctrl)
            self._last_ctrl_key = key
        return (time.perf_counter() - t0) * 1000.0


