#!/usr/bin/env python3
"""MiniCPM5-1B 4K-16K+ Multi-Turn Dialogue Engine on Hi3403/SS928V100 (EulerPi-A).

Integrates:
  - Tier-1 Paged Online-Softmax `decode_paged16k.om` (constant 25.8 MB TEMP for 1K..32K+ tokens)
  - Calibrated `prefill.om` for position-0 BOS attention sink (cached once, optional unload to save 687 MB MMZ)
  - Fast C-argmax `head_flat.om` executor (~14 ms total vs ~37 ms pure Python) with ctypes fallback
  - Contiguous MMZ `PagedKVPool` with hierarchical SHA-256 Automatic Prefix Caching
  - Intra-page multi-turn continuation (zero recompute on Turn 2..N!)
  - O(1) zero-copy multi-session switching
  - O(1) zero-copy Attention-Sink + Sliding-Window eviction when conversation exceeds max_active_pages
"""
from __future__ import annotations

import argparse
import array
import ctypes
from dataclasses import dataclass
import math
import mmap
import os
import struct
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None  # type: ignore[assignment]

try:
    from .board_acl_paged import LoadedModel, SvpAclRuntime
    from .fast_spec_loader import get_fast_spec
    from .paged_kv_manager import (
        HEAD_DIM,
        MASK_NEG,
        PAGE_SLOTS,
        PagedKVPool,
        PagedSession,
        _ZERO_HASH,
    )
except ImportError:
    from board_acl_paged import LoadedModel, SvpAclRuntime
    from fast_spec_loader import get_fast_spec
    from paged_kv_manager import (
        HEAD_DIM,
        MASK_NEG,
        PAGE_SLOTS,
        PagedKVPool,
        PagedSession,
        _ZERO_HASH,
    )

_BASE_ROOT = os.environ.get("PICO_MINICPM5_ROOT", "/opt/pico-minicpm5")
_PAGED_MODEL_DIR = os.environ.get("PICO_PAGED_MODELS", "/opt/pico-minicpm5-paged/models")
DEFAULT_DECODE_PAGED_OM = os.path.join(_PAGED_MODEL_DIR, "decode_paged16k.om")
DEFAULT_PREFILL_B16_OM = os.path.join(_PAGED_MODEL_DIR, "prefill_b16_paged16k.om")
DEFAULT_PREFILL_OM = os.path.join(_BASE_ROOT, "models", "prefill.om")
B16_CHUNK = 16
DEFAULT_HEAD_OM = os.path.join(_BASE_ROOT, "models", "head_flat.om")
DEFAULT_EMBED_BIN = os.path.join(_BASE_ROOT, "assets", "token_embedding.f16.bin")
DEFAULT_TOKENIZER_JSON = os.path.join(_BASE_ROOT, "assets", "tokenizer.json")
DEFAULT_EXEC_BIN = os.path.join(_BASE_ROOT, "app", "bin", "pico_persistent_acl_executor.aarch64")
DEFAULT_LIB_DIR = os.environ.get("PICO_RUNTIME_LIB", os.path.join(_BASE_ROOT, "app", "lib"))

HIDDEN = 1536
VOCAB = 130560
ROPE_THETA = 5_000_000.0
EOS_IDS = {1, 130073}
IM_END_ID = 130073
BOS_ID = 0

# Precomputed RoPE inverse frequencies and sparse matrix byte offsets (only 256 non-zeros out of 16,384!)
_HALF_DIM = HEAD_DIM // 2
_INV_FREQ = tuple(1.0 / (ROPE_THETA ** ((2.0 * i) / HEAD_DIM)) for i in range(_HALF_DIM))
_ROPE_OFFS = tuple(
    (
        (i * HEAD_DIM + i) * 4,
        ((i + _HALF_DIM) * HEAD_DIM + (i + _HALF_DIM)) * 4,
        ((i + _HALF_DIM) * HEAD_DIM + i) * 4,
        (i * HEAD_DIM + (i + _HALF_DIM)) * 4,
    )
    for i in range(_HALF_DIM)
)

# Precompiled structs for C4 embedding & persistent head executor wire protocol
_UNPACK_1536_F16 = struct.Struct("<1536e").unpack_from
_PACK_1536_C4 = struct.Struct("<" + "f12x" * HIDDEN).pack
_PACK_F32 = struct.Struct("<f").pack
_PACK_INTO_F32 = struct.Struct("<f").pack_into
_PACK_U64 = struct.Struct("<Q").pack
_UNPACK_U64 = struct.Struct("<Q").unpack

_REQ_MAGIC = 827409744    # 'PEQ1'
_RESP_MAGIC = 827540816   # 'PES1'
_READY_MAGIC = 827480144  # 'PER1'
_PROTO_VER = 1
_OP_SHUTDOWN = 2
_OP_EXECUTE_RESIDENT = 4
_OP_ARGMAX = 5
_FLAG_PAYLOAD = 0

_ST_READY = struct.Struct("<IHHII")
_ST_COUNTS = struct.Struct("<II")
_ST_REQ = struct.Struct("<IHHIIII")
_ST_RESP = struct.Struct("<IHHIIII")
_ST_WRITE = struct.Struct("<IIQQ")


def read_mmz_used_mb() -> float:
    try:
        txt = open("/proc/umap/media-mem").read()
        for line in reversed(txt.splitlines()):
            if "used=" in line:
                part = line.split("used=")[1].split("KB")[0]
                return int(part) / 1024.0
    except Exception:
        pass
    return -1.0


class MmapEmbedTable:
    """Zero-RAM mmap reader for MiniCPM5 token_embedding.f16.bin -> C4-strided FP32 bytes (with LRU cache)."""

    def __init__(self, path: str = DEFAULT_EMBED_BIN, cache_max: int = 4096):
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_COPY)
        self._cache: Dict[int, bytes] = {}
        self._cache_max = cache_max
        self._c_lib = get_fast_spec()
        self._mm_base = ctypes.addressof(ctypes.c_char.from_buffer(self._mm, 0)) if self._c_lib is not None else 0

    def get_c4(self, tok_id: int) -> bytes:
        hit = self._cache.get(tok_id)
        if hit is not None:
            return hit
        if self._c_lib is not None:
            buf = (ctypes.c_ubyte * (HIDDEN * 16))()
            self._c_lib.fast_unpack_f16_to_c4(self._mm_base + tok_id * HIDDEN * 2, ctypes.addressof(buf))
            out = bytes(buf)
        else:
            vals = _UNPACK_1536_F16(self._mm, tok_id * HIDDEN * 2)
            out = _PACK_1536_C4(*vals)
        if len(self._cache) >= self._cache_max:
            self._cache.clear()
        self._cache[tok_id] = out
        return out

    def write_c4_to_addr(self, tok_id: int, dst_addr: int, dst_mv: memoryview, dst_off: int):
        """Ultra-fast direct mmap->C4 write into MMZ address (`0.03 ms` even on cold miss!)."""
        if self._c_lib is not None:
            self._c_lib.fast_unpack_f16_to_c4(self._mm_base + tok_id * HIDDEN * 2, dst_addr + dst_off)
        else:
            dst_mv[dst_off : dst_off + HIDDEN * 16] = self.get_c4(tok_id)

    def close(self):
        self._cache.clear()
        self._mm.close()
        self._f.close()


class SparseRopeWriter:
    """Writes only the 256 non-zero entries of the 128x128 RoPE rotation matrix in ~0.5 ms."""

    def __init__(self):
        self.buf = bytearray(HEAD_DIM * HEAD_DIM * 4)
        self._c_lib = get_fast_spec()
        self._c_cos = (ctypes.c_float * _HALF_DIM)()
        self._c_sin = (ctypes.c_float * _HALF_DIM)()
        self._c_offs = (ctypes.c_uint32 * 8)()

    def write_into_slots_addr(self, dst_addr: int, dst_mv: memoryview, base_offs: Sequence[int], pos: int):
        """C-accelerated multi-slot sparse RoPE write (`0.04 ms` vs `1.5 ms` Python!)."""
        if self._c_lib is not None:
            n = len(base_offs)
            cos = math.cos
            sin = math.sin
            inv = _INV_FREQ
            cc = self._c_cos
            cs = self._c_sin
            for i in range(_HALF_DIM):
                ang = pos * inv[i]
                cc[i] = cos(ang)
                cs[i] = sin(ang)
            co = self._c_offs
            for j in range(n):
                co[j] = base_offs[j]
            self._c_lib.fast_write_rope_multi(dst_addr, co, n, cc, cs)
            return
        self.write_into_slots(dst_mv, base_offs, pos)

    def build(self, pos: int) -> bytearray:
        buf = self.buf
        pi = _PACK_INTO_F32
        cos = math.cos
        sin = math.sin
        inv = _INV_FREQ
        offs = _ROPE_OFFS
        for i in range(_HALF_DIM):
            ang = pos * inv[i]
            c = cos(ang)
            s = sin(ang)
            o0, o1, o2, o3 = offs[i]
            pi(buf, o0, c)
            pi(buf, o1, c)
            pi(buf, o2, -s)
            pi(buf, o3, s)
        return buf

    def write_into(self, dst_mv: memoryview, base_off: int, pos: int):
        """Write only the 256 non-zero cos/sin floats directly into a pre-zeroed MMZ buffer."""
        pi = _PACK_INTO_F32
        cos = math.cos
        sin = math.sin
        inv = _INV_FREQ
        offs = _ROPE_OFFS
        for i in range(_HALF_DIM):
            ang = pos * inv[i]
            c = cos(ang)
            s = sin(ang)
            o0, o1, o2, o3 = offs[i]
            pi(dst_mv, base_off + o0, c)
            pi(dst_mv, base_off + o1, c)
            pi(dst_mv, base_off + o2, -s)
            pi(dst_mv, base_off + o3, s)

    def write_into_slots(self, dst_mv: memoryview, base_offs: Sequence[int], pos: int):
        """Compute trig ONCE for `pos` and write only the 256 non-zero floats into each pre-zeroed slot."""
        if len(base_offs) == 1:
            self.write_into(dst_mv, base_offs[0], pos)
            return
        pi = _PACK_INTO_F32
        cos = math.cos
        sin = math.sin
        inv = _INV_FREQ
        offs = _ROPE_OFFS
        for i in range(_HALF_DIM):
            ang = pos * inv[i]
            c = cos(ang)
            s = sin(ang)
            ns = -s
            o0, o1, o2, o3 = offs[i]
            for base_off in base_offs:
                pi(dst_mv, base_off + o0, c)
                pi(dst_mv, base_off + o1, c)
                pi(dst_mv, base_off + o2, ns)
                pi(dst_mv, base_off + o3, s)


class FastHeadExecutor:
    """Runs head_flat.om + native C OP_ARGMAX via shipping persistent executor (~14 ms total!)."""

    def __init__(self, head_om: str = DEFAULT_HEAD_OM, exec_bin: str = DEFAULT_EXEC_BIN, lib_dir: str = DEFAULT_LIB_DIR):
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        self.proc = subprocess.Popen(
            [exec_bin, "--model", head_om],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        # Read startup handshake: _ST_READY = <IHHII (16 B: magic, ver, status, model_count, error_bytes)
        ready_raw = self._read_exact(_ST_READY.size)
        magic, ver, status, mcnt, ebytes = _ST_READY.unpack(ready_raw)
        if status != 0 or mcnt != 1:
            err = self._read_exact(ebytes).decode("utf-8", "replace") if ebytes else ""
            raise RuntimeError(f"FastHeadExecutor startup failed: status={status} mcnt={mcnt} {err}")
        in_c, out_c = _ST_COUNTS.unpack(self._read_exact(_ST_COUNTS.size))
        self.in_sizes = [_UNPACK_U64(self._read_exact(8))[0] for _ in range(in_c)]
        self.out_sizes = [_UNPACK_U64(self._read_exact(8))[0] for _ in range(out_c)]
        self.public_inputs = min(3, len(self.in_sizes))
        self._req_exec = _ST_REQ.pack(_REQ_MAGIC, _PROTO_VER, _OP_EXECUTE_RESIDENT, 0, self.public_inputs, 0, 1)
        self._req_argmax = _ST_REQ.pack(_REQ_MAGIC, _PROTO_VER, _OP_ARGMAX, 0, 0, 0, 0)
        self._write_hdr = _ST_WRITE.pack(0, _FLAG_PAYLOAD, 0, HIDDEN * 16)

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                err = self.proc.stderr.read().decode("utf-8", "replace")
                raise EOFError(f"FastHeadExecutor pipe closed early ({len(buf)}/{n}): {err}")
            buf.extend(chunk)
        return bytes(buf)

    def predict(self, hidden_c4: bytes) -> Tuple[int, float, float]:
        t0 = time.perf_counter()
        w = self.proc.stdin.write
        w(self._req_exec)
        w(self._write_hdr)
        w(hidden_c4)
        w(self._req_argmax)
        self.proc.stdin.flush()

        # Resp 1: execute_resident (0 outputs): (magic, ver, rsv, status, count, err, model)
        r1 = _ST_RESP.unpack(self._read_exact(_ST_RESP.size))
        if r1[3] != 0 or r1[4] != 0:
            raise RuntimeError(f"FastHeadExecutor exec error: {r1}")
        # Resp 2: argmax (1 output = 8 B: <If)
        r2 = _ST_RESP.unpack(self._read_exact(_ST_RESP.size))
        if r2[3] != 0 or r2[4] != 1:
            raise RuntimeError(f"FastHeadExecutor argmax error: {r2}")
        sz = _UNPACK_U64(self._read_exact(8))[0]
        assert sz == 8
        tok_id, logit = struct.unpack("<If", self._read_exact(8))
        return int(tok_id), float(logit), (time.perf_counter() - t0) * 1000.0

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(_ST_REQ.pack(_REQ_MAGIC, _PROTO_VER, _OP_SHUTDOWN, 0, 0, 0, 0))
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


class CtypesHeadExecutor:
    """Pure Python ctypes fallback for head_flat.om (zero subprocesses)."""

    def __init__(self, rt: SvpAclRuntime, head_om: str = DEFAULT_HEAD_OM):
        self.model: LoadedModel = rt.load_model(head_om)

    def predict(self, hidden_c4: bytes) -> Tuple[int, float, float]:
        t0 = time.perf_counter()
        self.model.write_input(0, hidden_c4)
        self.model.execute()
        raw = self.model.read_output(0)
        arr = array.array("f")
        arr.frombytes(raw[: VOCAB * 4])
        best_v = max(arr)
        best_i = arr.index(best_v)
        return int(best_i), float(best_v), (time.perf_counter() - t0) * 1000.0

    def close(self):
        self.model.unload()


@dataclass
class TurnMetrics:
    session_id: str
    turn_index: int
    prompt_total_toks: int
    prefill_executed_toks: int
    reused_prefix_cache_pages: int
    reused_prefix_cache_toks: int
    reused_tail_toks: int
    generated_toks: int
    stop_reason: str
    ttft_ms: float
    prefill_ms: float
    decode_total_ms: float
    decode_ms_per_tok: float
    decode_tok_per_s: float
    npu_decode_ms_per_tok: float
    head_ms_per_tok: float
    active_pages: int
    active_ctx_toks: int
    next_rope_pos: int
    evicted_pages_this_turn: int
    total_evicted_pages: int
    mmz_used_mb: float
    reply_text: str


class MiniCPM5PagedEngine:
    """Production 4K-16K+ Multi-Turn PagedAttention Dialogue Engine on SS928V100."""

    def __init__(
        self,
        decode_paged_om: str = DEFAULT_DECODE_PAGED_OM,
        prefill_b16_om: Optional[str] = DEFAULT_PREFILL_B16_OM,
        prefill_om: str = DEFAULT_PREFILL_OM,
        head_om: str = DEFAULT_HEAD_OM,
        embed_bin: str = DEFAULT_EMBED_BIN,
        tokenizer_json: str = DEFAULT_TOKENIZER_JSON,
        max_pages: int = 24,
        max_active_pages: int = 16,
        sink_pages: int = 1,
        use_fast_head: bool = True,
        unload_prefill_after_bos: bool = True,
    ):
        assert 2 <= max_active_pages <= max_pages <= 64
        self.max_active_pages = max_active_pages
        self.sink_pages = sink_pages
        self.tok = Tokenizer.from_file(tokenizer_json)
        self.embed = MmapEmbedTable(embed_bin)
        self.rope = SparseRopeWriter()

        # Reusable tail_mask cache (avoid rebuilding 4096 B mask from scratch each token!)
        self._zero_mask_base = b"\x00" * 4096
        self._neg_mask_base = struct.pack("<1024f", *([MASK_NEG] * 1024))
        self._mask_buf = bytearray(self._neg_mask_base)
        self._mask_last_valid = -1

        self.rt = SvpAclRuntime(device_id=0)
        self.pool = PagedKVPool(self.rt, max_pages=max_pages)

        # 1) Calibrated position-0 BOS attention-sink KV cache (prefill.om)
        self._bos_cache: Dict[int, Tuple[bytes, bytes, bytes]] = {}
        self.prefill_model: Optional[LoadedModel] = self.rt.load_model(prefill_om)
        self.k_idx_pre, self.v_idx_pre = self._identify_kv_outputs(self.prefill_model, paged=False)
        # Precompute & cache BOS token 0 at position 0!
        self._compute_pos0(BOS_ID)
        if unload_prefill_after_bos:
            self.prefill_model.unload()
            self.prefill_model = None

        # 2) Full 24-layer Paged Online-Softmax Decode OM (constant 25.8 MB TEMP!)
        self.decode_model: LoadedModel = self.rt.load_model(decode_paged_om)
        self.decode_model.rebind_input(3, self.pool.k_pool)
        self.decode_model.rebind_input(4, self.pool.v_pool)
        self.k_idx_dec, self.v_idx_dec = self._identify_kv_outputs(self.decode_model, paged=True)

        # 2b) Optional Weight-Shared Batch-16 Paged Prefill OM (constant 8.0 MB TEMP, raw FP16 KV export!)
        self.prefill_b16_model: Optional[LoadedModel] = None
        self._b16_bufs = []
        self._b16_in0 = self._b16_in1 = self._b16_in2 = None
        self._b16_out0 = self._b16_out1 = self._b16_out2 = None
        if prefill_b16_om and os.path.isfile(prefill_b16_om):
            m16 = self.rt.load_model(prefill_b16_om)
            self._b16_in0 = self.rt.alloc(B16_CHUNK * 24576, zero=False)
            self._b16_in1 = self.rt.alloc(B16_CHUNK * 4096, zero=False)
            self._b16_in2 = self.rt.alloc(B16_CHUNK * 65536, zero=True)
            self._b16_out0 = self.rt.alloc(B16_CHUNK * 12288, zero=False)
            self._b16_out1 = self.rt.alloc(B16_CHUNK * 12288, zero=False)
            self._b16_out2 = self.rt.alloc(B16_CHUNK * 24576, zero=False)
            self._b16_bufs = [
                self._b16_in0, self._b16_in1, self._b16_in2,
                self._b16_out0, self._b16_out1, self._b16_out2,
            ]
            m16.rebind_input(0, self._b16_in0)
            m16.rebind_input(1, self._b16_in1)
            m16.rebind_input(2, self._b16_in2)
            m16.rebind_input(3, self.pool.k_pool)
            m16.rebind_input(4, self.pool.v_pool)
            m16.rebind_output(0, self._b16_out0)
            m16.rebind_output(1, self._b16_out1)
            m16.rebind_output(2, self._b16_out2)
            self.prefill_b16_model = m16

        # 3) Fast C-argmax head_flat.om executor (with clean ctypes fallback)
        self.head_mode = "fast_c_argmax"
        if use_fast_head and os.path.isfile(DEFAULT_EXEC_BIN):
            try:
                self.head = FastHeadExecutor(head_om=head_om)
            except Exception as e:
                print(f"[warn] FastHeadExecutor failed ({e}); falling back to ctypes head", file=sys.stderr)
                self.head = CtypesHeadExecutor(self.rt, head_om=head_om)
                self.head_mode = "ctypes_py_argmax"
        else:
            self.head = CtypesHeadExecutor(self.rt, head_om=head_om)
            self.head_mode = "ctypes_py_argmax"

        self.sessions: Dict[str, PagedSession] = {}

    def _make_tail_mask(self, valid_past: int) -> bytearray:
        """Build [1024] FP32 mask: [0..valid_past)=0.0, [valid_past..1023)=-64.0, [1023]=0.0."""
        if valid_past == self._mask_last_valid + 1 and valid_past > 0:
            _PACK_INTO_F32(self._mask_buf, (valid_past - 1) * 4, 0.0)
            self._mask_last_valid = valid_past
            return self._mask_buf
        self._mask_buf[:] = self._neg_mask_base
        if valid_past > 0:
            self._mask_buf[0 : valid_past * 4] = b"\x00" * (valid_past * 4)
        _PACK_INTO_F32(self._mask_buf, PAGE_SLOTS * 4, 0.0)
        self._mask_last_valid = valid_past
        return self._mask_buf

    def _identify_kv_outputs(self, model: LoadedModel, paged: bool) -> Tuple[int, int]:
        hid = self.embed.get_c4(BOS_ID)
        model.write_input(0, hid)
        model.write_input(1, self._make_tail_mask(0))
        if paged:
            self.pool.activate_page_table([0])
        seen = []
        for pos in (0, 1):
            model.write_input(2, self.rope.build(pos))
            model.execute()
            seen.append((model.read_output(0), model.read_output(1)))
        moved = [i for i in range(2) if seen[0][i] != seen[1][i]]
        assert len(moved) == 1, f"Structural KV ID failed: moved={moved}"
        return moved[0], 1 - moved[0]

    def _compute_pos0(self, tok_id: int) -> Tuple[bytes, bytes, bytes]:
        if tok_id in self._bos_cache:
            return self._bos_cache[tok_id]
        if self.prefill_model is None:
            raise RuntimeError(f"prefill.om was unloaded and pos0 token {tok_id} is not cached!")
        self.prefill_model.write_input(0, self.embed.get_c4(tok_id))
        self.prefill_model.write_input(1, self._make_tail_mask(0))
        self.prefill_model.write_input(2, self.rope.build(0))
        self.prefill_model.execute()
        res = (
            self.prefill_model.read_output(self.k_idx_pre),
            self.prefill_model.read_output(self.v_idx_pre),
            self.prefill_model.read_output(2),
        )
        self._bos_cache[tok_id] = res
        return res

    def _maybe_seal_and_evict(self, session: PagedSession) -> int:
        """Seal tail page if full (1023 tokens), open next writable page, and apply O(1) eviction if needed."""
        evicted = 0
        if session.tail_len == PAGE_SLOTS:
            tail_pid = session.page_table[-1]
            parent_hash = session.page_hashes[-1] if session.page_hashes else _ZERO_HASH
            page_toks = session.resident_tokens[-PAGE_SLOTS:]
            canon_pid, bhash, _dedup = self.pool.seal_page(tail_pid, parent_hash, page_toks)
            session.page_table[-1] = canon_pid
            session.page_hashes.append(bhash)
            new_tail = self.pool.alloc_page()
            session.page_table.append(new_tail)
            session.tail_len = 0
            if len(session.page_table) > self.max_active_pages:
                evicted = self.pool.evict_session_sliding_window(
                    session, max_active_pages=self.max_active_pages, sink_pages=self.sink_pages
                )
        return evicted

    def _step_b16_chunk(self, session: PagedSession, chunk_ids: Sequence[int]) -> Tuple[float, int]:
        """Advance `session` by 16 tokens in ONE Batch-16 Paged Prefill NPU pass (raw FP16 KV scatter!)."""
        assert self.prefill_b16_model is not None and len(chunk_ids) == B16_CHUNK
        assert session.next_pos > 0 and session.tail_len + B16_CHUNK <= PAGE_SLOTS
        if not session.page_table:
            session.page_table.append(self.pool.alloc_page())
            session.tail_len = 0

        self.pool.activate_page_table(session.page_table)
        self.pool.set_tail_len(session.tail_len)

        in0_mv = self._b16_in0.mv
        in1_mv = self._b16_in1.mv
        in2_mv = self._b16_in2.mv
        z4k = self._zero_mask_base
        n4k = self._neg_mask_base
        start_pos = session.next_pos
        tail_len = session.tail_len
        for b, tid in enumerate(chunk_ids):
            in0_mv[b * 24576 : (b + 1) * 24576] = self.embed.get_c4(int(tid))
            self.rope.write_into(in2_mv, b * 65536, start_pos + b)
            n4 = (tail_len + b + 1) * 4
            mbase = b * 4096
            in1_mv[mbase : mbase + n4] = z4k[:n4]
            in1_mv[mbase + n4 : mbase + 4096] = n4k[n4:]

        npu_ms = self.prefill_b16_model.execute()
        tail_pid = session.page_table[-1]
        self.pool.scatter_chunk_kv_fp16(tail_pid, tail_len, self._b16_out0.mv, self._b16_out1.mv, B16_CHUNK)

        session.tail_len += B16_CHUNK
        session.next_pos += B16_CHUNK
        session.resident_tokens.extend(int(t) for t in chunk_ids)
        session.last_hidden_c4 = bytes(self._b16_out2.mv[(B16_CHUNK - 1) * 24576 : B16_CHUNK * 24576])
        evicted = self._maybe_seal_and_evict(session)
        return npu_ms, evicted

    def _step_one_token(self, session: PagedSession, tok_id: int) -> Tuple[float, int]:
        """Advance `session` by ONE token (`tok_id`), handling pos=0 BOS sink, page sealing, and O(1) eviction."""
        if not session.page_table:
            session.page_table.append(self.pool.alloc_page())
            session.tail_len = 0

        if session.next_pos == 0:
            t0 = time.perf_counter()
            k_cur, v_cur, hid_c4 = self._compute_pos0(tok_id)
            npu_ms = (time.perf_counter() - t0) * 1000.0
        else:
            self.pool.activate_page_table(session.page_table)
            self.decode_model.write_input(0, self.embed.get_c4(tok_id))
            self.decode_model.write_input(1, self._make_tail_mask(session.tail_len))
            self.decode_model.write_input(2, self.rope.build(session.next_pos))
            npu_ms = self.decode_model.execute()
            k_cur = self.decode_model.read_output(self.k_idx_dec)
            v_cur = self.decode_model.read_output(self.v_idx_dec)
            hid_c4 = self.decode_model.read_output(2)

        # Scatter K/V into active tail page
        tail_pid = session.page_table[-1]
        self.pool.scatter_token_kv(tail_pid, session.tail_len, k_cur, v_cur)
        session.tail_len += 1
        session.next_pos += 1
        session.resident_tokens.append(tok_id)
        session.last_hidden_c4 = hid_c4

        evicted = self._maybe_seal_and_evict(session)
        return npu_ms, evicted

    def create_session(self, session_id: str, system_prompt: str = "You are a helpful assistant.") -> PagedSession:
        if session_id in self.sessions:
            self.close_session(session_id)
        sess = PagedSession(session_id=session_id)
        if system_prompt:
            sess.messages.append({"role": "system", "content": system_prompt})
        self.sessions[session_id] = sess
        return sess

    def close_session(self, session_id: str):
        sess = self.sessions.pop(session_id, None)
        if sess is not None:
            self.pool.release_session(sess)

    def _render_turn_delta(self, session: PagedSession, user_text: str) -> List[int]:
        """Build exact MiniCPM5 wire delta token IDs for the next user turn."""
        is_first_user = not any(m["role"] == "user" for m in session.messages)
        if is_first_user:
            parts = ["<s>"]
            if session.messages and session.messages[0]["role"] == "system":
                parts.extend(("<|im_start|>system\n", session.messages[0]["content"], "<|im_end|>\n"))
            parts.extend((
                "<|im_start|>user\n", user_text, "<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ))
            text = "".join(parts)
        else:
            # Continue seamlessly from prior assistant turn!
            # Ensure prior turn closed with <|im_end|>
            prefix = "\n" if (session.resident_tokens and session.resident_tokens[-1] == IM_END_ID) else "<|im_end|>\n"
            text = (
                f"{prefix}<|im_start|>user\n{user_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        return self.tok.encode(text, add_special_tokens=False).ids

    def prefill_token_ids(self, session: PagedSession, token_ids: Sequence[int]) -> Tuple[int, int, int, int, float]:
        """Prefill `token_ids` into `session`, automatically leveraging Prefix Cache on fresh sessions!

        Returns (executed_toks, reused_sealed_pages, reused_prefix_toks, evicted_pages, prefill_ms).
        """
        t0 = time.perf_counter()
        reused_pages = 0
        reused_toks = 0
        evicted_total = 0

        # Fresh session: check Automatic Block-Hashed Prefix Cache for full 1023-token sealed pages!
        start_idx = 0
        if session.next_pos == 0 and len(token_ids) > PAGE_SLOTS:
            matched_pids, matched_hashes, matched_toks = self.pool.match_prefix_pages(token_ids)
            if matched_pids:
                session.page_table = list(matched_pids)
                session.page_hashes = list(matched_hashes)
                session.page_table.append(self.pool.alloc_page())
                session.tail_len = 0
                session.next_pos = matched_toks
                session.resident_tokens = list(token_ids[:matched_toks])
                reused_pages = len(matched_pids)
                reused_toks = matched_toks
                session.prefix_cache_page_hits += reused_pages
                session.prefix_cache_tok_hits += reused_toks
                start_idx = matched_toks
                # Apply sliding window immediately if matched prefix itself exceeds max_active_pages
                if len(session.page_table) > self.max_active_pages:
                    evicted_total += self.pool.evict_session_sliding_window(
                        session, max_active_pages=self.max_active_pages, sink_pages=self.sink_pages
                    )

        executed = 0
        idx = start_idx
        total_n = len(token_ids)
        while idx < total_n:
            rem = total_n - idx
            if (
                self.prefill_b16_model is not None
                and session.next_pos > 0
                and rem >= B16_CHUNK
                and (session.tail_len + B16_CHUNK) <= PAGE_SLOTS
            ):
                _, ev = self._step_b16_chunk(session, token_ids[idx : idx + B16_CHUNK])
                evicted_total += ev
                executed += B16_CHUNK
                idx += B16_CHUNK
            else:
                _, ev = self._step_one_token(session, int(token_ids[idx]))
                evicted_total += ev
                executed += 1
                idx += 1

        return executed, reused_pages, reused_toks, evicted_total, (time.perf_counter() - t0) * 1000.0

    def chat_turn(
        self,
        session: PagedSession,
        user_text: str,
        max_new: int = 128,
        stop_on_eos: bool = True,
        on_token: Optional[Callable[[int, str], None]] = None,
    ) -> TurnMetrics:
        """Execute one complete multi-turn user->assistant exchange on `session`."""
        turn_idx = sum(1 for m in session.messages if m["role"] == "user") + 1
        reused_tail_toks = session.active_tokens
        if reused_tail_toks > 0:
            session.tail_reuse_tok_hits += reused_tail_toks

        delta_ids = self._render_turn_delta(session, user_text)
        session.messages.append({"role": "user", "content": user_text})

        t_turn_start = time.perf_counter()
        exec_prefill, reused_pc_pages, reused_pc_toks, ev_pre, prefill_ms = self.prefill_token_ids(
            session, delta_ids
        )

        # Generate assistant tokens greedily
        gen_ids: List[int] = []
        npu_dec_times: List[float] = []
        head_times: List[float] = []
        ev_dec = 0
        stop_reason = "max_new"

        t_dec_start = time.perf_counter()
        first_tok_ms = 0.0
        for step in range(max_new):
            assert session.last_hidden_c4 is not None
            nxt_tok, _logit, head_ms = self.head.predict(session.last_hidden_c4)
            head_times.append(head_ms)
            if step == 0:
                first_tok_ms = (time.perf_counter() - t_turn_start) * 1000.0

            if stop_on_eos and nxt_tok in EOS_IDS:
                # Feed EOS (<|im_end|>) into KV so subsequent turns continue seamlessly!
                npu_ms, ev = self._step_one_token(session, nxt_tok)
                ev_dec += ev
                stop_reason = "eos"
                break

            gen_ids.append(nxt_tok)
            if on_token is not None:
                on_token(nxt_tok, self.tok.decode([nxt_tok]))

            npu_ms, ev = self._step_one_token(session, nxt_tok)
            npu_dec_times.append(npu_ms)
            ev_dec += ev

        decode_total_ms = (time.perf_counter() - t_dec_start) * 1000.0
        reply_text = self.tok.decode(gen_ids)
        session.messages.append({"role": "assistant", "content": reply_text})

        n_gen = max(1, len(gen_ids))
        dec_ms_tok = decode_total_ms / n_gen
        npu_avg = (sum(npu_dec_times) / len(npu_dec_times)) if npu_dec_times else 0.0
        head_avg = (sum(head_times) / len(head_times)) if head_times else 0.0

        return TurnMetrics(
            session_id=session.session_id,
            turn_index=turn_idx,
            prompt_total_toks=reused_tail_toks + len(delta_ids),
            prefill_executed_toks=exec_prefill,
            reused_prefix_cache_pages=reused_pc_pages,
            reused_prefix_cache_toks=reused_pc_toks,
            reused_tail_toks=reused_tail_toks,
            generated_toks=len(gen_ids),
            stop_reason=stop_reason,
            ttft_ms=round(first_tok_ms, 2),
            prefill_ms=round(prefill_ms, 2),
            decode_total_ms=round(decode_total_ms, 2),
            decode_ms_per_tok=round(dec_ms_tok, 2),
            decode_tok_per_s=round(1000.0 / dec_ms_tok, 2) if dec_ms_tok > 0 else 0.0,
            npu_decode_ms_per_tok=round(npu_avg, 2),
            head_ms_per_tok=round(head_avg, 2),
            active_pages=session.active_pages,
            active_ctx_toks=session.active_tokens,
            next_rope_pos=session.next_pos,
            evicted_pages_this_turn=ev_pre + ev_dec,
            total_evicted_pages=session.total_evicted_pages,
            mmz_used_mb=round(read_mmz_used_mb(), 1),
            reply_text=reply_text,
        )

    def close(self):
        for sid in list(self.sessions.keys()):
            self.close_session(sid)
        self.head.close()
        for b in self._b16_bufs:
            b.free()
        self._b16_bufs.clear()
        if self.prefill_b16_model is not None:
            self.prefill_b16_model.unload()
            self.prefill_b16_model = None
        self.decode_model.unload()
        if self.prefill_model is not None:
            self.prefill_model.unload()
        self.pool.free()
        self.rt.close()
        self.embed.close()


def main():
    ap = argparse.ArgumentParser(description="MiniCPM5-1B 4K-16K Multi-Turn PagedAttention Chat (SS928V100)")
    ap.add_argument("--decode-om", default=DEFAULT_DECODE_PAGED_OM)
    ap.add_argument("--prefill-b16-om", default=DEFAULT_PREFILL_B16_OM)
    ap.add_argument("--no-b16", action="store_true", help="Disable Batch-16 paged prefill acceleration")
    ap.add_argument("--max-pages", type=int, default=24)
    ap.add_argument("--max-active-pages", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--system", default="You are a concise, accurate assistant.")
    args = ap.parse_args()

    b16_path = None if args.no_b16 else args.prefill_b16_om
    print(f"Loading MiniCPM5 PagedAttention Engine (max_pages={args.max_pages}, max_active={args.max_active_pages}, b16={bool(b16_path)})...")
    eng = MiniCPM5PagedEngine(
        decode_paged_om=args.decode_om,
        prefill_b16_om=b16_path,
        max_pages=args.max_pages,
        max_active_pages=args.max_active_pages,
    )
    print(f"Ready! head_mode={eng.head_mode}, pool={eng.pool.stats()}, mmz_used={read_mmz_used_mb():.1f} MB")
    sess = eng.create_session("cli", system_prompt=args.system)
    try:
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except EOFError:
                break
            if not user_text or user_text.lower() in ("/quit", "/exit"):
                break
            sys.stdout.write("Assistant> ")
            sys.stdout.flush()
            m = eng.chat_turn(
                sess,
                user_text,
                max_new=args.max_new,
                on_token=lambda _tid, s: (sys.stdout.write(s), sys.stdout.flush()),
            )
            print(
                f"\n[Turn {m.turn_index} | ctx={m.active_ctx_toks} tok ({m.active_pages}p) | "
                f"TTFT={m.ttft_ms:.0f}ms | {m.decode_tok_per_s:.2f} tok/s (NPU={m.npu_decode_ms_per_tok:.1f}ms, head={m.head_ms_per_tok:.1f}ms) | "
                f"reused={m.reused_prefix_cache_toks + m.reused_tail_toks} tok | evicted={m.total_evicted_pages}p | MMZ={m.mmz_used_mb:.0f}MB]"
            )
    finally:
        eng.close()


if __name__ == "__main__":
    main()
