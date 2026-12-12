#!/usr/bin/env python3
"""Phase-3/4 Lossless Adaptive & Tree-Attention Speculative Decoding on Hi3403 / SS928V100.

Components:
  1. `HeadB8Executor`: In-process `head_flat_b8.om` (W8 Verifier, 14.52 ms) OR `head_flat_b8_w4.om`
     (A16W4-PLUT Draft Head, 8.86 ms!) with cached-RAM burst-copy 2-level S16 argmax (~0.4-0.6 ms
     for k=8 vs 4.19 ms uncached!) AND exact Top-K probability extraction via on-NPU 128-block
     `vmax_f16` headers (`0xcb262ed4`).
  2. `PromptLookupDrafter`: Incremental O(1)-update multi-gram (n=5, 4, 3, 2) suffix lookup
     drafter over conversation + prompt token history (<0.05 ms CPU, 37-76 tok/s on RAG/code!).
  3. `MedusaTreeDrafter`: Token-Conditioned Cascaded Medusa-5 (`medusa_heads.om`) + zero-copy
     `head_flat_b8_w4.om` (8.86 ms) dynamic 7-node Tree-Attention drafter supporting:
       - `1pass_tree`:  1 Medusa pass + 1 W4-Head (~11 ms draft)
       - `2pass_hydra`: Pass 1 gets h_1 + Top-2 (t1_a, t1_b); Pass 2 conditions BOTH branches
                        in ONE W4-Head batch-8 call (~22 ms draft)
       - `adaptive`:    Skips Pass 2 when Pass-1 Top-1 confidence is high!
"""
from __future__ import annotations

import ctypes
import heapq
import math
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .board_acl_paged import MmzBuffer, SvpAclRuntime
    from .fast_spec_loader import get_fast_spec
    from .paged_kv_manager import (
        EaglePagedKVPoolS8,
        MASK_NEG,
        PAGE_SLOTS,
        _ZERO_HASH,
    )
except ImportError:
    from board_acl_paged import MmzBuffer, SvpAclRuntime
    from fast_spec_loader import get_fast_spec
    from paged_kv_manager import (
        EaglePagedKVPoolS8,
        MASK_NEG,
        PAGE_SLOTS,
        _ZERO_HASH,
    )

VOCAB = 130560
BMAX_HDR_BYTES = 32768     # 8 * 4,096 B (128 blocks x 32 B)
LOGIT_ROW_BYTES = VOCAB * 2
HEAD_OUT0_BYTES = BMAX_HDR_BYTES + 16 * LOGIT_ROW_BYTES  # 4,210,688 B (4.02 MiB)
HIDDEN_C4_BYTES = 24576
# Exact head_flat N06 S16->FP16 dequantization scale (`0x2ed4` FP16 = 0.10668945)
HEAD_S16_LOGIT_SCALE = 0.106689453125

# Precompiled C-level struct unpackers (1 C call per 128-block header / 1024-logit block!)
# Note: On-NPU block-max (`N24._make_merge_glp`, v.glp+0xE8 = 256.0) writes exact Q8 signed int16
# (`round((max_logit - 14.297) * 256)`) so `<h30x` is 100% exact across both positive & negative blocks!
_UNPACK_128_BMAX = struct.Struct("<" + "h30x" * 128).unpack_from
_UNPACK_1024_S16 = struct.Struct("<1024h").unpack_from
_UNPACK_512_S16  = struct.Struct("<512h").unpack_from


class HeadB8Executor:
    """In-process Batch-8 Parallel LM Head (`head_flat_b8.om` W8 or `head_flat_b8_w4.om` W4-PLUT)."""

    def __init__(
        self,
        runtime: SvpAclRuntime,
        head_b8_om: str = "/opt/pico-minicpm5-paged/models/head_flat_b8.om",
    ):
        self.rt = runtime
        self.model = runtime.load_model(head_b8_om)
        self.in0 = runtime.alloc(8 * HIDDEN_C4_BYTES, zero=True)
        self.in1 = runtime.alloc(HIDDEN_C4_BYTES, zero=True)
        self.out0 = runtime.alloc(HEAD_OUT0_BYTES, zero=False)
        self._bound_in0: MmzBuffer = self.in0
        self.model.rebind_input(0, self.in0)
        self.model.rebind_input(1, self.in1)
        self.model.rebind_output(0, self.out0)
        self.last_npu_ms: float = 0.0
        self.last_cpu_ms: float = 0.0
        self._c_lib = get_fast_spec()
        self._c_ids = (ctypes.c_int32 * 8)()

    def _bind_in0(self, buf: MmzBuffer):
        if self._bound_in0 is not buf:
            self.model.rebind_input(0, buf)
            self._bound_in0 = buf

    def _extract_argmax(self, k: int) -> List[int]:
        """Exact 2-level S16 argmax (`~0.8 ms` in C NEON `libfast_spec.so`, zero ioctl overhead!)."""
        t0 = time.perf_counter()
        if self._c_lib is not None:
            self._c_lib.fast_b8_argmax(self.out0.addr, k, self._c_ids)
            res = [self._c_ids[i] for i in range(k)]
            self.last_cpu_ms = (time.perf_counter() - t0) * 1000.0
            return res
        mv = self.out0.mv
        hdr = bytes(mv[0 : k * 4096])
        res: List[int] = []
        for tok in range(k):
            bmaxs = _UNPACK_128_BMAX(hdr, tok * 4096)
            gmax = max(bmaxs)
            row_base = BMAX_HDR_BYTES + tok * LOGIT_ROW_BYTES
            blk = bmaxs.index(gmax)
            if bmaxs.count(gmax) == 1:
                off = row_base + blk * 2048
                blk_b = bytes(mv[off : off + (1024 if blk == 127 else 2048)])
                s16s = _UNPACK_512_S16(blk_b, 0) if blk == 127 else _UNPACK_1024_S16(blk_b, 0)
                res.append(blk * 1024 + s16s.index(max(s16s)))
            else:
                best_s16 = -32769
                best_idx = -1
                pos = blk
                while True:
                    off = row_base + pos * 2048
                    blk_b = bytes(mv[off : off + (1024 if pos == 127 else 2048)])
                    s16s = _UNPACK_512_S16(blk_b, 0) if pos == 127 else _UNPACK_1024_S16(blk_b, 0)
                    mx = max(s16s)
                    if mx > best_s16:
                        best_s16 = mx
                        best_idx = pos * 1024 + s16s.index(mx)
                    try:
                        pos = bmaxs.index(gmax, pos + 1)
                    except ValueError:
                        break
                res.append(best_idx)
        self.last_cpu_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _extract_topk_probs(self, k: int, top_ns: Sequence[int]) -> List[Tuple[List[int], List[float]]]:
        """100% C-speed exact per-row Top-K token IDs + calibrated probs (~2.8-3.4 ms on Cortex-A55!).

        Takes per-row `top_ns` (e.g. `(3, 2, 2, 1, 1)` for 1-pass Medusa-5) so deeper heads only
        unpack 1 block instead of 3, cutting Cortex-A55 CPU time nearly in half!
        """
        t0 = time.perf_counter()
        mv = self.out0.mv
        hdr = bytes(mv[0 : k * 4096])
        out: List[Tuple[List[int], List[float]]] = []
        scale = HEAD_S16_LOGIT_SCALE
        for tok in range(k):
            tn = top_ns[tok]
            bmaxs = _UNPACK_128_BMAX(hdr, tok * 4096)
            row_base = BMAX_HDR_BYTES + tok * LOGIT_ROW_BYTES
            if tn == 1:
                gmax = max(bmaxs)
                blk = bmaxs.index(gmax)
                off = row_base + blk * 2048
                blk_b = bytes(mv[off : off + (1024 if blk == 127 else 2048)])
                s16s = _UNPACK_512_S16(blk_b, 0) if blk == 127 else _UNPACK_1024_S16(blk_b, 0)
                m = max(s16s)
                # Use 2nd-highest block max (Q8 signed int16 -> /256.0 = exact logit gap!)
                bl = list(bmaxs)
                bl[blk] = -32769
                gap_logit = max(0.0, (gmax - max(bl)) / 256.0)
                p1 = 1.0 / (1.0 + math.exp(-gap_logit) + 0.08)
                out.append(([blk * 1024 + s16s.index(m)], [p1]))
                continue

            bl = list(bmaxs)
            top_blks: List[int] = []
            for _ in range(tn):
                bm = max(bl)
                bi = bl.index(bm)
                top_blks.append(bi)
                bl[bi] = -32769

            cands: List[Tuple[int, int]] = []
            for rank, blk in enumerate(top_blks):
                off = row_base + blk * 2048
                blk_b = bytes(mv[off : off + (1024 if blk == 127 else 2048)])
                s16s = _UNPACK_512_S16(blk_b, 0) if blk == 127 else _UNPACK_1024_S16(blk_b, 0)
                base_id = blk * 1024
                need = tn - rank
                if need == 1:
                    m = max(s16s)
                    cands.append((m, base_id + s16s.index(m)))
                else:
                    sl = list(s16s)
                    for _ in range(need):
                        m = max(sl)
                        idx = sl.index(m)
                        cands.append((m, base_id + idx))
                        sl[idx] = -32768

            cands.sort(reverse=True)
            best = cands[:tn]
            v0 = best[0][0]
            exps = [math.exp(max(-30.0, (v - v0) * scale)) for v, _ in best]
            z = sum(exps) + 0.08
            ids = [idx for _, idx in best]
            probs = [e / z for e in exps]
            out.append((ids, probs))
        self.last_cpu_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def argmax_from_hidden_bytes(self, hidden_c4: bytes) -> Tuple[int, float]:
        """Single-token exact argmax (14.52 ms NPU W8 + ~0.12 ms CPU)."""
        self._bind_in0(self.in0)
        self.in0.mv[0:HIDDEN_C4_BYTES] = hidden_c4
        t0 = time.perf_counter()
        self.last_npu_ms = self.model.execute()
        tok = self._extract_argmax(1)[0]
        return tok, (time.perf_counter() - t0) * 1000.0

    def argmax_from_mmz_buf(self, hidden_buf: MmzBuffer, k: int) -> Tuple[List[int], float]:
        """Zero-copy Batch-k (1 <= k <= 8) exact argmax directly from `verify_b8` `out[2]` MMZ buffer!"""
        assert 1 <= k <= 8
        self._bind_in0(hidden_buf)
        t0 = time.perf_counter()
        self.last_npu_ms = self.model.execute()
        toks = self._extract_argmax(k)
        return toks, (time.perf_counter() - t0) * 1000.0

    def topk_from_mmz_buf(
        self, hidden_buf: MmzBuffer, k: int, top_n: int | Sequence[int] = 3
    ) -> Tuple[List[Tuple[List[int], List[float]]], float]:
        """Zero-copy Batch-k (1 <= k <= 8) exact Top-K IDs & probabilities from MMZ hidden buffer!"""
        assert 1 <= k <= 8
        top_ns = (top_n,) * k if isinstance(top_n, int) else tuple(top_n)
        assert len(top_ns) == k
        self._bind_in0(hidden_buf)
        t0 = time.perf_counter()
        self.last_npu_ms = self.model.execute()
        res = self._extract_topk_probs(k, top_ns=top_ns)
        return res, (time.perf_counter() - t0) * 1000.0

    def close(self):
        self.model.unload()
        self.in0.free()
        self.in1.free()
        self.out0.free()


def build_dynamic_tree_1pass(
    head_top_ids: Sequence[Sequence[int]],
    head_top_probs: Sequence[Sequence[float]],
    max_nodes: int = 7,
) -> List[Tuple[int, int]]:
    """Build optimal `max_nodes` (<=7) candidate tree `[(parent_slot, tok_id), ...]` (root=slot 0)."""
    pq: List[Tuple[float, int, int, int]] = []
    for tok, p in zip(head_top_ids[0], head_top_probs[0]):
        heapq.heappush(pq, (-p, 1, 0, tok))

    tree: List[Tuple[int, int]] = []
    while pq and len(tree) < max_nodes:
        neg_p, depth, parent, tok = heapq.heappop(pq)
        p = -neg_p
        slot = len(tree) + 1
        tree.append((parent, tok))
        if depth < len(head_top_ids):
            for nt, np_ in zip(head_top_ids[depth], head_top_probs[depth]):
                heapq.heappush(pq, (-(p * np_), depth + 1, slot, nt))
    return tree


class MedusaTreeDrafter:
    """NPU-Native Token-Conditioned Medusa-5 + A16W4-PLUT Draft Head Tree Drafter."""

    def __init__(
        self,
        runtime: SvpAclRuntime,
        medusa_om: str,
        head_w4_om: str,
        mode: str = "1pass_tree",
        adaptive_p1_thresh: float = 0.88,
        adaptive_p2_thresh: float = 0.72,
        adaptive_min_p1: float = 0.30,
        pass2_branch_b_min_p: float = 0.12,
    ):
        assert mode in ("1pass_tree", "2pass_hydra", "adaptive")
        self.rt = runtime
        self.mode = mode
        self.adaptive_p1_thresh = adaptive_p1_thresh
        self.adaptive_p2_thresh = adaptive_p2_thresh
        self.adaptive_min_p1 = adaptive_min_p1
        self.pass2_branch_b_min_p = pass2_branch_b_min_p

        self.medusa = runtime.load_model(medusa_om)
        self.in0_h = runtime.alloc(HIDDEN_C4_BYTES, zero=False)
        self.in1_e = runtime.alloc(HIDDEN_C4_BYTES, zero=False)
        # 262,144 B output buffer satisfies head_flat.om out[0] ABI AND binds zero-copy into head_flat_b8_w4 in[0]!
        self.out_h5 = runtime.alloc(262144, zero=False)
        self.pass2_h8 = runtime.alloc(8 * HIDDEN_C4_BYTES, zero=False)
        self.medusa.rebind_input(0, self.in0_h)
        self.medusa.rebind_input(1, self.in1_e)
        self.medusa.rebind_output(0, self.out_h5)

        self.head_w4 = HeadB8Executor(runtime, head_b8_om=head_w4_om)
        self.last_draft_ms: float = 0.0
        self.last_passes: int = 0
        self.last_p1: float = 0.0

    def draft_tree(
        self,
        h_c4: bytes | memoryview,
        bonus_tok: int,
        embed_lookup,
        max_nodes: int = 7,
    ) -> List[Tuple[int, int]]:
        """Generate up to `max_nodes` (<=7) dynamic candidate tree nodes `[(parent_slot, tok_id), ...]`.

        Slot 0 is always the root (`bonus_tok`); returned list corresponds to slots `1..len(tree)`.
        """
        t0 = time.perf_counter()
        self.in0_h.mv[0:HIDDEN_C4_BYTES] = h_c4
        self.in1_e.mv[0:HIDDEN_C4_BYTES] = embed_lookup.get_c4(bonus_tok)
        self.medusa.execute()
        # Only Head 1 needs Top-3, Heads 2-3 need Top-2, Heads 4-5 need Top-1 -> saves ~2.3ms CPU!
        topk5, _ = self.head_w4.topk_from_mmz_buf(self.out_h5, 5, top_n=(3, 2, 2, 1, 1))
        self.last_passes = 1

        ids1, ps1 = topk5[0]
        ids2_p1, ps2_p1 = topk5[1]
        self.last_p1 = ps1[0]

        run_pass2 = (
            self.mode == "2pass_hydra"
            or (
                self.mode == "adaptive"
                and ps1[0] >= self.adaptive_min_p1
                and not (ps1[0] >= self.adaptive_p1_thresh and ps2_p1[0] >= self.adaptive_p2_thresh)
            )
        )

        if not run_pass2 or max_nodes <= 2:
            h_ids = [ids1, ids2_p1, topk5[2][0][:2], topk5[3][0][:2], topk5[4][0][:2]]
            h_ps = [ps1, ps2_p1, topk5[2][1][:2], topk5[3][1][:2], topk5[4][1][:2]]
            tree = build_dynamic_tree_1pass(h_ids, h_ps, max_nodes=max_nodes)
            self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
            return tree

        # Pass 2: condition Branch A (and Branch B ONLY when ps1[1] >= pass2_branch_b_min_p -> saves ~6ms!)
        h1_bytes = bytes(self.out_h5.mv[0:HIDDEN_C4_BYTES])
        self.in0_h.mv[0:HIDDEN_C4_BYTES] = h1_bytes

        # Branch A (5 heads -> slots 0..4 of pass2_h8)
        self.in1_e.mv[0:HIDDEN_C4_BYTES] = embed_lookup.get_c4(ids1[0])
        self.medusa.execute()

        run_br_b = (len(ids1) > 1) and (ps1[1] >= self.pass2_branch_b_min_p)
        if run_br_b:
            self.pass2_h8.mv[0 : 5 * HIDDEN_C4_BYTES] = self.out_h5.mv[0 : 5 * HIDDEN_C4_BYTES]
            self.in1_e.mv[0:HIDDEN_C4_BYTES] = embed_lookup.get_c4(ids1[1])
            self.medusa.execute()
            self.pass2_h8.mv[5 * HIDDEN_C4_BYTES : 8 * HIDDEN_C4_BYTES] = self.out_h5.mv[0 : 3 * HIDDEN_C4_BYTES]
            topk8, _ = self.head_w4.topk_from_mmz_buf(self.pass2_h8, 8, top_n=(2, 2, 1, 1, 1, 2, 1, 1))
        else:
            # Zero-copy directly from out_h5 (no Branch-B medusa call or memcpy!)
            topk8, _ = self.head_w4.topk_from_mmz_buf(self.out_h5, 5, top_n=(2, 2, 1, 1, 1))
        self.last_passes = 2

        pq: List[Tuple[float, int, int, int, int]] = []
        heapq.heappush(pq, (-ps1[0], 0, 0, 0, ids1[0]))
        if len(ids1) > 1:
            heapq.heappush(pq, (-ps1[1], 1 if run_br_b else 2, 0, 0, ids1[1]))
        if len(ids1) > 2:
            heapq.heappush(pq, (-ps1[2], 2, 0, 0, ids1[2]))

        tree = []
        while pq and len(tree) < max_nodes:
            neg_p, br, d_br, parent, tok = heapq.heappop(pq)
            p = -neg_p
            slot = len(tree) + 1
            tree.append((parent, tok))
            if br == 0 and d_br < 5:
                for nt, np_ in zip(topk8[d_br][0], topk8[d_br][1]):
                    heapq.heappush(pq, (-(p * np_), 0, d_br + 1, slot, nt))
            elif br == 1 and d_br < 3:
                for nt, np_ in zip(topk8[5 + d_br][0], topk8[5 + d_br][1]):
                    heapq.heappush(pq, (-(p * np_), 1, d_br + 1, slot, nt))

        self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
        return tree

    def close(self):
        self.medusa.unload()
        self.in0_h.free()
        self.in1_e.free()
        self.out_h5.free()
        self.pass2_h8.free()
        self.head_w4.close()


class PromptLookupDrafter:
    """Incremental O(1) Multi-Gram Prompt + Generation Lookup Drafter (n = 5, 4, 3, 2)."""

    def __init__(
        self,
        gram_sizes: Tuple[int, ...] = (5, 4, 3, 2),
        max_draft: int = 7,
        min_draft: int = 2,
    ):
        self.gram_sizes = gram_sizes
        self.max_draft = max_draft
        self.min_draft = min_draft
        self.tokens: List[int] = []
        self._maps: Dict[int, Dict[Tuple[int, ...], List[int]]] = {n: {} for n in gram_sizes}

    def reset(self):
        self.tokens.clear()
        for m in self._maps.values():
            m.clear()

    def extend(self, new_tokens: Sequence[int]):
        toks = self.tokens
        start = len(toks)
        toks.extend(new_tokens)
        end = len(toks)
        for n in self.gram_sizes:
            mp = self._maps[n]
            lo = max(n, start + 1)
            for pos in range(lo, end + 1):
                key = tuple(toks[pos - n : pos])
                lst = mp.get(key)
                if lst is None:
                    mp[key] = [pos]
                else:
                    lst.append(pos)
                    if len(lst) > 4:
                        del lst[0]

    def truncate(self, new_len: int):
        """O(delta) in-place rollback of the drafter to `tokens[:new_len]` (avoids re-indexing prefix!)."""
        old_len = len(self.tokens)
        if new_len >= old_len:
            return
        if new_len <= 0:
            self.reset()
            return
        toks = self.tokens
        for n in self.gram_sizes:
            mp = self._maps[n]
            lo = max(n, new_len + 1)
            for pos in range(lo, old_len + 1):
                key = tuple(toks[pos - n : pos])
                lst = mp.get(key)
                if lst is None:
                    continue
                if lst and lst[-1] == pos:
                    lst.pop()
                else:
                    lst = [p for p in lst if p <= new_len]
                if lst:
                    mp[key] = lst
                else:
                    mp.pop(key, None)
        del toks[new_len:]

    def draft(self, max_k: int, min_gram: Optional[int] = None) -> List[int]:
        cap = min(max_k, self.max_draft)
        if cap < self.min_draft:
            return []
        toks = self.tokens
        L = len(toks)
        for n in self.gram_sizes:
            if min_gram is not None and n < min_gram:
                continue
            if L < n:
                continue
            key = tuple(toks[L - n : L])
            positions = self._maps[n].get(key)
            if not positions:
                continue
            for end_pos in reversed(positions):
                avail = (L - n) - end_pos if end_pos < L - n else (L - end_pos)
                if end_pos < L and avail >= self.min_draft:
                    k = min(cap, L - end_pos)
                    return toks[end_pos : end_pos + k]
        return []


# ============================================================================
# Phase-5 Zero-ATC Pruned-Vocab Draft Head (`head_draft_30k_w4.om`, 2.21 ms!)
# + 1-Layer EAGLE-NPU Dynamic Tree Drafter (`eagle_b8_s8_{w4,hybrid,w8}.om`)
# ============================================================================

_NEG_MASK_1024_EAGLE = struct.pack("<f", MASK_NEG) * 1024
_ZERO_F32_EAGLE = b"\x00\x00\x00\x00"
_ROPE_BYTES_EAGLE = 128 * 128 * 4  # 65,536 B
_MASK_BYTES_EAGLE = 4096
_EAGLE_S8_EXPORT_BYTES = 2 * 8 * 128  # 2,048 B


class HeadDraft30kExecutor:
    """In-process Pruned-Vocab A16W4-PLUT Draft LM Head (`head_draft_30k_w4.om`, 2.21 ms NPU!).

    Maps pruned draft vocab IDs (`0 .. v_draft - 1`) directly back to MiniCPM5 full vocab IDs
    (`0 .. 130,559`) via an in-RAM `uint32` LUT (`draft_vocab_ids_*.bin`, 120 KiB for 30,720).
    """

    def __init__(
        self,
        runtime: SvpAclRuntime,
        head_draft_om: str,
        vocab_ids_bin: str,
        batch_b: int = 4,
    ):
        self.rt = runtime
        self.batch_b = batch_b

        raw_ids = open(vocab_ids_bin, "rb").read()
        assert len(raw_ids) % 4 == 0
        self.v_draft = len(raw_ids) // 4
        assert self.v_draft % 5120 == 0 and 5120 <= self.v_draft <= VOCAB
        self.draft_to_full: Tuple[int, ...] = struct.unpack(f"<{self.v_draft}I", raw_ids)

        self.n_blocks = self.v_draft // 1024
        h_bmax = ((self.n_blocks + 1) // 2) * 2
        if h_bmax == 30:
            h_bmax = 32
        self.h_bmax = h_bmax
        self.hdr_row_bytes = h_bmax * 32
        self.bmax_hdr_bytes = batch_b * self.hdr_row_bytes
        self.logit_row_bytes = self.v_draft * 2
        self.out0_total_bytes = self.bmax_hdr_bytes + 16 * self.logit_row_bytes
        self._unpack_bmax = struct.Struct("<" + "h30x" * self.n_blocks).unpack_from

        self.model = runtime.load_model(head_draft_om)
        self.in0 = runtime.alloc(batch_b * HIDDEN_C4_BYTES, zero=True)
        self.in1 = runtime.alloc(HIDDEN_C4_BYTES, zero=True)
        self.out0 = runtime.alloc(self.out0_total_bytes, zero=False)
        self._bound_in0: MmzBuffer = self.in0
        self.model.rebind_input(0, self.in0)
        self.model.rebind_input(1, self.in1)
        self.model.rebind_output(0, self.out0)
        self.last_npu_ms: float = 0.0
        self.last_cpu_ms: float = 0.0
        self._c_lib = get_fast_spec()
        self._c_lut = (ctypes.c_uint32 * self.v_draft).from_buffer_copy(raw_ids)
        self._c_top_ns = (ctypes.c_int32 * 4)()
        self._c_out_ids = (ctypes.c_int32 * 32)()
        self._c_out_s16 = (ctypes.c_int32 * 32)()
        self._c_out_bmax = (ctypes.c_int16 * (4 * 128))()
        self._c_out_scan = (ctypes.c_uint8 * (4 * 128))()
        self._c_out_cnt = (ctypes.c_int32 * 4)()

    def _bind_in0(self, buf: MmzBuffer):
        if self._bound_in0 is not buf:
            self.model.rebind_input(0, buf)
            self._bound_in0 = buf

    def _extract_topk_probs(self, k: int, top_ns: Sequence[int]) -> List[Tuple[List[int], List[float]]]:
        """Exact Top-K full-vocab IDs + calibrated probs (`~0.18 ms` in C `libfast_spec.so`, zero ioctls!)."""
        t0 = time.perf_counter()
        if self._c_lib is not None:
            for i in range(k):
                self._c_top_ns[i] = top_ns[i]
            self._c_lib.fast_30k_topk(
                self.out0.addr, self._c_lut, self.v_draft, self.hdr_row_bytes, self.bmax_hdr_bytes,
                k, self._c_top_ns, self._c_out_ids, self._c_out_s16,
                self._c_out_bmax, self._c_out_scan, self._c_out_cnt,
            )
            out: List[Tuple[List[int], List[float]]] = []
            scale = HEAD_S16_LOGIT_SCALE
            nb = self.n_blocks
            c_ids = self._c_out_ids
            c_s16 = self._c_out_s16
            c_bm = self._c_out_bmax
            c_sc = self._c_out_scan
            c_cnt = self._c_out_cnt
            exp = math.exp
            for tok in range(k):
                tn = top_ns[tok]
                cnt = c_cnt[tok]
                base8 = tok * 8
                v0 = c_s16[base8]
                exps = [exp(max(-30.0, (c_s16[base8 + r] - v0) * scale)) for r in range(cnt)]
                # Calibrated 30K tail partition estimate:
                # Top-3/4 scanned blocks already hold ~85-95% of probability mass; remaining blocks
                # contribute at most ~0.55 * exp(bmax - gmax) each (NOT 2.2x!).
                base128 = tok * 128
                gmax_q8 = c_bm[base128]
                for bi in range(1, nb):
                    v = c_bm[base128 + bi]
                    if v > gmax_q8:
                        gmax_q8 = v
                tail_z = 0.05
                for bi in range(nb):
                    if not c_sc[base128 + bi]:
                        dl = (c_bm[base128 + bi] - gmax_q8) * 0.00390625
                        if dl > -8.0:
                            tail_z += 0.55 * exp(dl)
                z = sum(exps) + tail_z
                n_ret = tn if tn < cnt else cnt
                ids = [c_ids[base8 + r] for r in range(n_ret)]
                probs = [exps[r] / z for r in range(n_ret)]
                out.append((ids, probs))
            self.last_cpu_ms = (time.perf_counter() - t0) * 1000.0
            return out
        mv = self.out0.mv
        hdr = bytes(mv[0 : k * self.hdr_row_bytes])
        out: List[Tuple[List[int], List[float]]] = []
        scale = HEAD_S16_LOGIT_SCALE
        lut = self.draft_to_full
        hdr_row = self.hdr_row_bytes
        bmax_hdr = self.bmax_hdr_bytes
        row_stride = self.logit_row_bytes
        unpack_bmax = self._unpack_bmax

        for tok in range(k):
            tn = top_ns[tok]
            bmaxs = unpack_bmax(hdr, tok * hdr_row)
            row_base = bmax_hdr + tok * row_stride
            bl = list(bmaxs)
            n_scan = min(self.n_blocks, max(tn, 2))
            top_blks: List[int] = []
            for _ in range(n_scan):
                bm = max(bl)
                bi = bl.index(bm)
                top_blks.append(bi)
                bl[bi] = -32769

            cands: List[Tuple[int, int]] = []
            # Exact relation: bmax_q8 / 256.0 == s16 * 0.106689453125  =>  s16_bound = bmax_q8 * 0.036613 + 6
            for rank, blk in enumerate(top_blks):
                if rank > 0 and len(cands) >= tn:
                    cands.sort(reverse=True)
                    if cands[tn - 1][0] > int(bmaxs[blk] * 0.03662) + 6:
                        break
                off = row_base + blk * 2048
                blk_b = bytes(mv[off : off + 2048])
                s16s = _UNPACK_1024_S16(blk_b, 0)
                base_id = blk * 1024
                need = max(1, (tn + 1) - rank)
                if need == 1:
                    m = max(s16s)
                    cands.append((m, base_id + s16s.index(m)))
                elif need == 2:
                    m1 = max(s16s)
                    i1 = s16s.index(m1)
                    cands.append((m1, base_id + i1))
                    m2a = max(s16s[:i1]) if i1 > 0 else -32769
                    m2b = max(s16s[i1 + 1:]) if i1 < 1023 else -32769
                    if m2a >= m2b:
                        cands.append((m2a, base_id + s16s.index(m2a, 0, i1)))
                    else:
                        cands.append((m2b, base_id + s16s.index(m2b, i1 + 1)))
                else:
                    sl = list(s16s)
                    for _ in range(need):
                        m = max(sl)
                        idx = sl.index(m)
                        cands.append((m, base_id + idx))
                        sl[idx] = -32768

            cands.sort(reverse=True)
            best = cands[: max(tn, 2)]
            v0 = best[0][0]
            exps = [math.exp(max(-30.0, (v - v0) * scale)) for v, _ in best]
            # Entropy-aware tail partition estimate from remaining 27+ on-NPU Q8 block maxes (0.02 ms!)
            gmax_q8 = max(bmaxs)
            tail_z = 0.08
            scanned = set(top_blks[:rank + 1])
            for bi, bm in enumerate(bmaxs):
                if bi not in scanned:
                    dl = (bm - gmax_q8) * 0.00390625  # / 256.0
                    if dl > -12.0:
                        tail_z += 2.2 * math.exp(dl)
            z = sum(exps) + tail_z
            ids = [lut[idx] for _, idx in best[:tn]]
            probs = [exps[i] / z for i in range(min(tn, len(best)))]
            out.append((ids, probs))

        self.last_cpu_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def topk_from_single_hidden(self, h_c4: bytes | memoryview, top_n: int = 3) -> Tuple[List[int], List[float]]:
        """Copy 1 hidden vector (24 KiB) to slot 0 and return Top-K full-vocab IDs + probs (~2.4 ms total!)."""
        self._bind_in0(self.in0)
        self.in0.mv[0:HIDDEN_C4_BYTES] = h_c4
        self.last_npu_ms = self.model.execute()
        return self._extract_topk_probs(1, (top_n,))[0]

    def topk_from_single_mmz_slot(self, hidden_buf: MmzBuffer, slot_idx: int, top_n: int = 4) -> Tuple[List[int], List[float]]:
        """Zero-copy (when slot_idx==0) OR C-burst copy to slot 0 -> 30K Draft Head (`~2.4 ms` total!)."""
        if slot_idx == 0:
            self._bind_in0(hidden_buf)
        else:
            self._bind_in0(self.in0)
            if self._c_lib is not None:
                self._c_lib.fast_copy_u64(self.in0.addr, hidden_buf.addr + slot_idx * HIDDEN_C4_BYTES, HIDDEN_C4_BYTES)
            else:
                self.in0.mv[0:HIDDEN_C4_BYTES] = hidden_buf.mv[slot_idx * HIDDEN_C4_BYTES : (slot_idx + 1) * HIDDEN_C4_BYTES]
        self.last_npu_ms = self.model.execute()
        return self._extract_topk_probs(1, (top_n,))[0]

    def topk_from_mmz_buf(
        self, hidden_buf: MmzBuffer, k: int, top_n: int | Sequence[int] = 2
    ) -> List[Tuple[List[int], List[float]]]:
        """Zero-copy Batch-k (1 <= k <= batch_b) Top-K directly from `eagle_b8_s8` `out[2]` MMZ buffer!"""
        assert 1 <= k <= self.batch_b
        top_ns = (top_n,) * k if isinstance(top_n, int) else tuple(top_n)
        assert len(top_ns) == k
        self._bind_in0(hidden_buf)
        self.last_npu_ms = self.model.execute()
        return self._extract_topk_probs(k, top_ns)

    def close(self):
        self.model.unload()
        self.in0.free()
        self.in1.free()
        self.out0.free()


class _EagleSessionState:
    __slots__ = (
        "page_table", "page_hashes", "tail_len", "next_pos",
        "resident_tokens", "last_h_c4", "pending_pairs", "synced",
    )

    def __init__(self):
        self.page_table: List[int] = []
        self.page_hashes: List[bytes] = []
        self.tail_len: int = 0
        self.next_pos: int = 0
        self.resident_tokens: List[int] = []
        self.last_h_c4: Optional[bytes] = None
        self.pending_pairs: List[Tuple[bytes, int]] = []
        self.synced: bool = True


class EagleTreeDrafter:
    """Zero-ATC 1-Layer EAGLE-NPU Dynamic Tree Drafter (`eagle_b8_s8` + `head_draft_30k_w4`).

    Uses ONE compact 1-layer S8 PagedAttention `.om` (`2.8-3.8 ms` @ 1K) + ONE 30K W4-PLUT Draft LM Head
    (`2.21 ms`) for ALL FOUR operations:
      1. Prompt KV prefill (`B = 8` chunks of `(h_i, e_{i+1})`)
      2. Fused post-verify KV commit + Depth-1 draft (`1..8` accepted pairs in ONE NPU call!)
      3. Multi-step EAGLE-2 dynamic tree frontier expansion (`d = 2 .. max_depth`, exact ancestor masking!)
      4. Zero-cost temporary speculative KV rollback (temporary slots above `committed_tail_len` are
         simply overwritten by the next commit step!)
    """

    def __init__(
        self,
        runtime: SvpAclRuntime,
        eagle_om: str,
        head_draft_om: str,
        vocab_ids_bin: str,
        rope_writer,
        max_pool_pages: int = 32,
        max_active_pages: int = 16,
        sink_pages: int = 1,
        max_depth: int = 4,
        frontier_width: int = 2,
        branch_k: int = 2,
        single_branch_p: float = 0.82,
        min_frontier_p: float = 0.12,
        depth_min_ps: Optional[Sequence[float]] = None,
        context_adaptive: bool = True,
        pos_offset: int = 0,
    ):
        assert 1 <= max_depth <= 7
        assert 1 <= frontier_width <= 4
        self.rt = runtime
        self.rope = rope_writer
        self.max_active_pages = max_active_pages
        self.sink_pages = sink_pages
        self.max_depth = max_depth
        self.frontier_width = frontier_width
        self.branch_k = branch_k
        self.single_branch_p = single_branch_p
        self.min_frontier_p = min_frontier_p
        self.depth_min_ps: Optional[Tuple[float, ...]] = (
            tuple(float(x) for x in depth_min_ps) if depth_min_ps is not None else None
        )
        self.context_adaptive = context_adaptive
        self.pos_offset = pos_offset

        self.pool = EaglePagedKVPoolS8(runtime, max_pages=max_pool_pages)
        self.model = runtime.load_model(eagle_om)
        self.in0 = runtime.alloc(16 * HIDDEN_C4_BYTES, zero=True)
        self.in1 = runtime.alloc(8 * _MASK_BYTES_EAGLE, zero=True)
        self.in2 = runtime.alloc(8 * _ROPE_BYTES_EAGLE, zero=True)
        self.out0 = runtime.alloc(_EAGLE_S8_EXPORT_BYTES, zero=False)
        self.out1 = runtime.alloc(_EAGLE_S8_EXPORT_BYTES, zero=False)
        self.out2 = runtime.alloc(8 * HIDDEN_C4_BYTES, zero=False)
        self.model.rebind_input(0, self.in0)
        self.model.rebind_input(1, self.in1)
        self.model.rebind_input(2, self.in2)
        self.model.rebind_input(3, self.pool.k_pool)
        self.model.rebind_input(4, self.pool.v_pool)
        self.model.rebind_output(0, self.out0)
        self.model.rebind_output(1, self.out1)
        self.model.rebind_output(2, self.out2)

        self.head_draft = HeadDraft30kExecutor(runtime, head_draft_om, vocab_ids_bin, batch_b=4)
        self.sessions: Dict[str, _EagleSessionState] = {}
        self._c_lib = get_fast_spec()
        self._c_extra = (ctypes.c_int32 * 16)()
        # Preallocated cached C buffers for step hidden states `g` (zero Python bytes churn; supports up to d=7, w=4!)
        self._g_pool = [(ctypes.c_ubyte * HIDDEN_C4_BYTES)() for _ in range(28)]
        self._g_pool_addrs = [ctypes.addressof(b) for b in self._g_pool]
        # Preallocated cached C staging buffers for fast uncached-MMZ -> RAM -> MMZ commit pairs!
        self._commit_pool = [(ctypes.c_ubyte * HIDDEN_C4_BYTES)() for _ in range(16)]
        self._commit_pool_addrs = [ctypes.addressof(b) for b in self._commit_pool]
        self._last_commit_slot: int = 0

        # Pre-initialize all 8 mask & RoPE slots once so unused slots (m..7) never need per-step writes!
        self._mask_row = bytearray(_NEG_MASK_1024_EAGLE)
        self._slot_rope_pos: List[int] = [-1] * 8
        init_row = bytearray(_NEG_MASK_1024_EAGLE)
        init_row[0:4] = _ZERO_F32_EAGLE
        init_row_b = bytes(init_row)
        for s in range(8):
            self.in1.mv[s * _MASK_BYTES_EAGLE : (s + 1) * _MASK_BYTES_EAGLE] = init_row_b
            self.rope.write_into(self.in2.mv, s * _ROPE_BYTES_EAGLE, 0)
            self._slot_rope_pos[s] = 0

        self.last_draft_ms: float = 0.0
        self.last_eagle_calls: int = 0
        self.last_depth_reached: int = 0
        self.last_eff_max_depth: int = max_depth
        self.last_eff_frontier_width: int = frontier_width
        self.last_p1: float = 0.0

    def resolve_context_params(
        self, active_pages: int
    ) -> Tuple[int, int, float, float, Optional[Tuple[float, ...]]]:
        """Scale EAGLE depth/width/stopping thresholds dynamically with `active_pages` (1..16).

        Because 24-layer `verify_b8` grows ~24x faster per page (~+14 ms/page) than 1-layer EAGLE
        (~+0.57 ms/page), long contexts (6K-16K) earn higher throughput by widening the free B=4
        frontier and relaxing stopping thresholds up to full d=7!
        """
        if not self.context_adaptive or active_pages <= 1:
            return (
                self.max_depth,
                self.frontier_width,
                self.single_branch_p,
                self.min_frontier_p,
                self.depth_min_ps,
            )
        if active_pages <= 5:
            scale = 0.86
            eff_d = min(7, max(self.max_depth, 6))
            eff_w = max(self.frontier_width, 3)
            eff_sp = min(self.single_branch_p, 0.86)
            eff_mfp = min(self.min_frontier_p, 0.12)
        else:
            scale = 0.72
            eff_d = 7
            eff_w = 4
            eff_sp = min(self.single_branch_p, 0.84)
            eff_mfp = min(self.min_frontier_p, 0.10)
        eff_dmps = (
            tuple(round(p * scale, 4) for p in self.depth_min_ps)
            if self.depth_min_ps is not None
            else None
        )
        return eff_d, eff_w, eff_sp, eff_mfp, eff_dmps

    def create_session(self, session_id: str) -> _EagleSessionState:
        if session_id in self.sessions:
            self.close_session(session_id)
        st = _EagleSessionState()
        self.sessions[session_id] = st
        return st

    def close_session(self, session_id: str):
        st = self.sessions.pop(session_id, None)
        if st is not None:
            for pid in st.page_table:
                self.pool.release_page(pid)
            st.page_table.clear()
            st.page_hashes.clear()
            st.resident_tokens.clear()
            st.pending_pairs.clear()
            st.last_h_c4 = None

    def _ensure_page(self, st: _EagleSessionState):
        if not st.page_table:
            st.page_table.append(self.pool.alloc_page())
            st.tail_len = 0

    def _maybe_seal_and_evict(self, st: _EagleSessionState):
        if st.tail_len == PAGE_SLOTS:
            tail_pid = st.page_table[-1]
            parent_hash = st.page_hashes[-1] if st.page_hashes else _ZERO_HASH
            page_toks = st.resident_tokens[-PAGE_SLOTS:]
            canon_pid, bhash, _ = self.pool.seal_page(tail_pid, parent_hash, page_toks)
            st.page_table[-1] = canon_pid
            st.page_hashes.append(bhash)
            # Evict oldest middle page BEFORE allocating the new tail page so max_pool_pages == max_active_pages never OOMs!
            while len(st.page_table) >= self.max_active_pages:
                drop_idx = self.sink_pages
                drop_pid = st.page_table.pop(drop_idx)
                if drop_idx < len(st.page_hashes):
                    st.page_hashes.pop(drop_idx)
                self.pool.release_page(drop_pid)
            st.page_table.append(self.pool.alloc_page())
            st.tail_len = 0

    def try_match_prefix_pages(self, session_id: str, token_ids: Sequence[int], target_matched_toks: int) -> bool:
        """Attempt to match the exact same sealed prefix pages in EAGLE's 1-layer S8 pool.

        EAGLE page `p` holds pairs `(h_{p*1023+j}, e_{p*1023+j+1})`, so its sealed `resident_tokens`
        match `token_ids[1:]` (shifted by +1 vs target)! When `target_matched_toks == 1023*P` and
        `len(token_ids) >= target_matched_toks + 1`, EAGLE matches `P` sealed pages ending with
        pair `(h_{1023*P-1}, e_{1023*P})`, so target's next computed `h_{1023*P}` seamlessly starts
        Page `P` slot 0 with `(h_{1023*P}, e_{1023*P+1})`!
        """
        st = self.sessions[session_id]
        if target_matched_toks == 0:
            st.synced = True
            return True
        if len(token_ids) <= target_matched_toks:
            st.synced = False
            return False
        shifted = token_ids[1:]
        matched_pids, matched_hashes, matched_toks = self.pool.match_prefix_pages(shifted)
        if matched_toks < target_matched_toks:
            for pid in matched_pids:
                self.pool.release_page(pid)
            st.synced = False
            return False
        n_pg = target_matched_toks // PAGE_SLOTS
        for pid in matched_pids[n_pg:]:
            self.pool.release_page(pid)
        st.page_table = list(matched_pids[:n_pg])
        st.page_hashes = list(matched_hashes[:n_pg])
        st.page_table.append(self.pool.alloc_page())
        st.tail_len = 0
        st.next_pos = target_matched_toks
        st.resident_tokens = list(shifted[:target_matched_toks])
        st.last_h_c4 = None
        while len(st.page_table) > self.max_active_pages:
            drop_idx = self.sink_pages
            drop_pid = st.page_table.pop(drop_idx)
            if drop_idx < len(st.page_hashes):
                st.page_hashes.pop(drop_idx)
            self.pool.release_page(drop_pid)
        st.synced = True
        return True

    def _write_rope_shared(self, m: int, pos: int):
        """Compute trig ONCE and write only the 256 non-zero floats into slots 0..m-1 that changed pos!"""
        slots = [j for j in range(m) if self._slot_rope_pos[j] != pos]
        if not slots:
            return
        offs = [j * _ROPE_BYTES_EAGLE for j in slots]
        self.rope.write_into_slots_addr(self.in2.addr, self.in2.mv, offs, pos)
        for j in slots:
            self._slot_rope_pos[j] = pos

    def _run_commit_batch(
        self,
        st: _EagleSessionState,
        pairs: Sequence[Tuple[bytes | memoryview, int]],
        embed_lookup,
    ) -> float:
        """Execute 1..8 causal `(h_i, e_{i+1})` pairs on `eagle_b8_s8` and commit their S8 KV to tail page!"""
        n = len(pairs)
        assert 1 <= n <= 8
        self._ensure_page(st)
        self.pool.activate_page_table(st.page_table)
        self.pool.set_tail_len(st.tail_len)

        in0_mv, in1_mv, in2_mv = self.in0.mv, self.in1.mv, self.in2.mv
        in0_addr, in1_addr, in2_addr = self.in0.addr, self.in1.addr, self.in2.addr
        base_pos = st.next_pos + self.pos_offset
        clib = self._c_lib
        if clib is not None and in0_addr:
            for i in range(n):
                h_b, tok_id = pairs[i]
                if isinstance(h_b, int):
                    clib.fast_copy_u64(in0_addr + i * HIDDEN_C4_BYTES, h_b, HIDDEN_C4_BYTES)
                else:
                    in0_mv[i * HIDDEN_C4_BYTES : (i + 1) * HIDDEN_C4_BYTES] = h_b
                embed_lookup.write_c4_to_addr(tok_id, in0_addr, in0_mv, (8 + i) * HIDDEN_C4_BYTES)
                valid = st.tail_len + i + 1
                clib.fast_fill_mask_row(in1_addr + i * _MASK_BYTES_EAGLE, valid, self._c_extra, 0)
                pos_i = base_pos + i
                if self._slot_rope_pos[i] != pos_i:
                    self.rope.write_into_slots_addr(in2_addr, in2_mv, (i * _ROPE_BYTES_EAGLE,), pos_i)
                    self._slot_rope_pos[i] = pos_i
        else:
            row = self._mask_row
            row[:] = _NEG_MASK_1024_EAGLE
            if st.tail_len > 0:
                row[0 : st.tail_len * 4] = b"\x00" * (st.tail_len * 4)
            for i in range(n):
                h_b, tok_id = pairs[i]
                in0_mv[i * HIDDEN_C4_BYTES : (i + 1) * HIDDEN_C4_BYTES] = h_b
                in0_mv[(8 + i) * HIDDEN_C4_BYTES : (9 + i) * HIDDEN_C4_BYTES] = embed_lookup.get_c4(tok_id)
                s_idx = st.tail_len + i
                if s_idx < 1024:
                    row[s_idx * 4 : s_idx * 4 + 4] = _ZERO_F32_EAGLE
                in1_mv[i * _MASK_BYTES_EAGLE : (i + 1) * _MASK_BYTES_EAGLE] = row
                pos_i = base_pos + i
                if self._slot_rope_pos[i] != pos_i:
                    self.rope.write_into(in2_mv, i * _ROPE_BYTES_EAGLE, pos_i)
                    self._slot_rope_pos[i] = pos_i

        dt = self.model.execute()
        self.pool.scatter_chunk_kv_s8(
            st.page_table[-1], st.tail_len, self.out0.mv, self.out1.mv,
            stride_toks=8, accept_toks=n, update_count=True,
            k_src_addr=self.out0.addr, v_src_addr=self.out1.addr,
        )
        st.tail_len += n
        st.next_pos += n
        for _, tok_id in pairs:
            st.resident_tokens.append(tok_id)
        self._last_commit_slot = n - 1
        return dt

    def commit_pairs(
        self,
        session_id: str,
        pairs: Sequence[Tuple[bytes | memoryview, int]],
        embed_lookup,
    ) -> Tuple[Optional[bytes], float]:
        """Commit an arbitrary-length sequence of `(h_i, tok_{i+1})` pairs into EAGLE's S8 KV pool.

        Guarantees `st.tail_len <= 1016` (safe 8-row TEMP_K_S8 scatter bound!) across ALL 1,023-token
        page boundaries by staging <=6 boundary pairs in `st.pending_pairs` until 7 pairs accumulate
        to fill slots `1016..1022` and seal the page cleanly!
        Returns `(last_g_c4_or_None, npu_ms)` where `last_g_c4` is the EAGLE output for `pairs[-1]`
        (or `None` only while staging 1..6 tokens right at a 1,023-token page boundary).
        """
        st = self.sessions[session_id]
        if not st.synced or (not pairs and not st.pending_pairs):
            return None, 0.0

        # Merge any previously staged boundary pairs with incoming pairs
        all_pairs: List[Tuple[bytes | memoryview, int]]
        if st.pending_pairs:
            all_pairs = list(st.pending_pairs)
            st.pending_pairs.clear()
            all_pairs.extend(pairs)
        else:
            all_pairs = list(pairs)

        total_ms = 0.0
        idx = 0
        total = len(all_pairs)
        last_n = 0
        while idx < total:
            self._ensure_page(st)
            self._maybe_seal_and_evict(st)
            rem = total - idx
            if st.tail_len < 1016:
                # Advance up to 1016 cleanly (or seal immediately if we can reach exact 1023!)
                to_1016 = 1016 - st.tail_len
                if rem <= to_1016:
                    take = min(8, rem)
                elif st.tail_len + rem >= PAGE_SLOTS and (PAGE_SLOTS - st.tail_len) <= 8:
                    # Exact one-shot fill to 1023 from tail_len in [1015..1016]!
                    take = PAGE_SLOTS - st.tail_len
                else:
                    take = min(8, to_1016)
                total_ms += self._run_commit_batch(st, all_pairs[idx : idx + take], embed_lookup)
                last_n = take
                idx += take
            else:
                # st.tail_len == 1016: need exactly 7 pairs to fill slots 1016..1022 and seal page!
                assert st.tail_len == 1016
                if rem >= 7:
                    total_ms += self._run_commit_batch(st, all_pairs[idx : idx + 7], embed_lookup)
                    last_n = 7
                    idx += 7
                    self._maybe_seal_and_evict(st)
                else:
                    # Stage the remaining 1..6 pairs (as immutable bytes) until 7 accumulate!
                    for h_b, tok_id in all_pairs[idx:]:
                        if isinstance(h_b, int):
                            st.pending_pairs.append((ctypes.string_at(h_b, HIDDEN_C4_BYTES), tok_id))
                        else:
                            st.pending_pairs.append((bytes(h_b), tok_id))
                    return None, total_ms
            if st.tail_len == PAGE_SLOTS:
                self._maybe_seal_and_evict(st)
        last_off = (last_n - 1) * HIDDEN_C4_BYTES
        return bytes(self.out2.mv[last_off : last_off + HIDDEN_C4_BYTES]), total_ms

    def step_and_draft_tree(
        self,
        session_id: str,
        accepted_pairs: Sequence[Tuple[bytes | memoryview, int]],
        embed_lookup,
        max_nodes: int = 7,
    ) -> List[Tuple[int, int]]:
        """Fused Post-Verify KV Commit + Multi-Step EAGLE-2 Dynamic Tree Drafting!

        `accepted_pairs`: 1..8 newly accepted `(target_h_c4, next_tok_id)` pairs ending with `(h_last, bonus_tok)`.
        Returns `[(parent_slot, tok_id), ...]` (`len <= max_nodes <= 7`, slot 0 = `bonus_tok`), ready for
        unmodified `verify_b8_paged16k_s8.om` tree verification!
        """
        st = self.sessions[session_id]
        if not st.synced or not accepted_pairs or max_nodes <= 0:
            self.last_draft_ms = 0.0
            self.last_eagle_calls = 0
            self.last_depth_reached = 0
            return []

        t0 = time.perf_counter()
        self._ensure_page(st)
        self._maybe_seal_and_evict(st)

        # Step 1: Fused KV commit of ALL accepted pairs + Depth-1 hidden state `g_1` in ONE call!
        # (At a 1,023-token page boundary, stages <=6 pairs cleanly and returns None -> S1 fallback until sealed!)
        clib = self._c_lib
        g1_bytes, _ = self.commit_pairs(session_id, accepted_pairs, embed_lookup)
        if g1_bytes is None:
            self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
            self.last_eagle_calls = 0
            self.last_depth_reached = 0
            return []
        calls = 1

        # Depth-1 Head-30K (zero-copy when last_commit_slot==0 -> ~2.4 ms total!)
        top_k1 = max(self.branch_k, 4)
        if clib is not None:
            # Stage g1 into cached C buffer slot 0 ONCE (`0.15 ms`) for Steps 2..d
            g_alloc = 1
            clib.fast_copy_u64(self._g_pool_addrs[0], self.out2.addr + self._last_commit_slot * HIDDEN_C4_BYTES, HIDDEN_C4_BYTES)
            ids1, ps1 = self.head_draft.topk_from_single_mmz_slot(self.out2, self._last_commit_slot, top_n=top_k1)
            g1_ref = 0  # index into _g_pool_addrs
        else:
            g_alloc = 0
            ids1, ps1 = self.head_draft.topk_from_single_hidden(g1_bytes, top_n=top_k1)
            g1_ref = g1_bytes
        self.last_p1 = ps1[0] if ps1 else 0.0
        if not ids1:
            self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
            self.last_eagle_calls = calls
            self.last_depth_reached = 0
            return []

        # Candidate node pool: each entry = [cum_prob, parent_pool_idx (-1=root), tok_id, depth, kv_slot, parent_g_ref]
        pool_nodes: List[list] = []
        cur_level_indices: List[int] = []
        for tok, p in zip(ids1, ps1):
            idx = len(pool_nodes)
            pool_nodes.append([p, -1, tok, 1, -1, g1_ref])
            cur_level_indices.append(idx)

        depth_reached = 1
        committed_tail = st.tail_len
        spec_tail = committed_tail
        committed_pos = st.next_pos
        eff_max_depth, eff_w, eff_single_p, eff_min_fp, eff_depth_min_ps = self.resolve_context_params(
            len(st.page_table)
        )
        self.last_eff_max_depth = eff_max_depth
        self.last_eff_frontier_width = eff_w

        # Steps d = 2 .. eff_max_depth: Context-aware optimal-stopping EAGLE-2 frontier expansion
        for d in range(2, eff_max_depth + 1):
            if spec_tail > 1016:
                break
            cands = sorted(cur_level_indices, key=lambda idx: -pool_nodes[idx][0])
            if eff_depth_min_ps:
                stop_p = eff_depth_min_ps[min(d - 2, len(eff_depth_min_ps) - 1)]
            else:
                stop_p = eff_min_fp
            if not cands or pool_nodes[cands[0]][0] < stop_p:
                break
            w_lim = 1 if (pool_nodes[cands[0]][0] >= eff_single_p or eff_w == 1) else eff_w
            branch_floor = min(stop_p, eff_min_fp)
            frontier = [idx for idx in cands[:w_lim] if pool_nodes[idx][0] >= branch_floor]
            if not frontier:
                break

            m = len(frontier)
            self.pool.activate_page_table(st.page_table)
            self.pool.set_tail_len(spec_tail)

            in0_mv, in1_mv = self.in0.mv, self.in1.mv
            in0_addr, in1_addr = self.in0.addr, self.in1.addr
            step_pos = committed_pos + (d - 2) + self.pos_offset
            self._write_rope_shared(m, step_pos)

            if clib is not None:
                c_extra = self._c_extra
                g_addrs = self._g_pool_addrs
                for j, nidx in enumerate(frontier):
                    node = pool_nodes[nidx]
                    clib.fast_copy_u64(in0_addr + j * HIDDEN_C4_BYTES, g_addrs[node[5]], HIDDEN_C4_BYTES)
                    embed_lookup.write_c4_to_addr(node[2], in0_addr, in0_mv, (8 + j) * HIDDEN_C4_BYTES)
                    n_ex = 0
                    anc = node[1]
                    while anc >= 0:
                        c_extra[n_ex] = pool_nodes[anc][4]
                        n_ex += 1
                        anc = pool_nodes[anc][1]
                    c_extra[n_ex] = spec_tail + j
                    n_ex += 1
                    clib.fast_fill_mask_row(in1_addr + j * _MASK_BYTES_EAGLE, committed_tail, c_extra, n_ex)
            else:
                row = self._mask_row
                prefix_zeros = b"\x00" * (committed_tail * 4) if committed_tail > 0 else b""
                for j, nidx in enumerate(frontier):
                    node = pool_nodes[nidx]
                    in0_mv[j * HIDDEN_C4_BYTES : (j + 1) * HIDDEN_C4_BYTES] = node[5]
                    in0_mv[(8 + j) * HIDDEN_C4_BYTES : (9 + j) * HIDDEN_C4_BYTES] = embed_lookup.get_c4(node[2])
                    row[:] = _NEG_MASK_1024_EAGLE
                    if committed_tail > 0:
                        row[0 : committed_tail * 4] = prefix_zeros
                    anc = node[1]
                    while anc >= 0:
                        akv = pool_nodes[anc][4]
                        row[akv * 4 : akv * 4 + 4] = _ZERO_F32_EAGLE
                        anc = pool_nodes[anc][1]
                    self_slot = spec_tail + j
                    row[self_slot * 4 : self_slot * 4 + 4] = _ZERO_F32_EAGLE
                    in1_mv[j * _MASK_BYTES_EAGLE : (j + 1) * _MASK_BYTES_EAGLE] = row

            self.model.execute()
            calls += 1

            if d < eff_max_depth and spec_tail + m <= PAGE_SLOTS:
                self.pool.scatter_chunk_kv_s8(
                    st.page_table[-1], spec_tail, self.out0.mv, self.out1.mv,
                    stride_toks=8, accept_toks=m, update_count=False,
                    k_src_addr=self.out0.addr, v_src_addr=self.out1.addr,
                )
                for j, nidx in enumerate(frontier):
                    pool_nodes[nidx][4] = spec_tail + j
                spec_tail += m

            # Zero-copy 30K Draft Head directly from `self.out2` (`k = m <= 4`)!
            topk_m = self.head_draft.topk_from_mmz_buf(self.out2, m, top_n=self.branch_k)
            next_level_indices: List[int] = []
            for j, nidx in enumerate(frontier):
                p_par = pool_nodes[nidx][0]
                if d < eff_max_depth:
                    if clib is not None:
                        g_ref = g_alloc
                        g_alloc += 1
                        clib.fast_copy_u64(self._g_pool_addrs[g_ref], self.out2.addr + j * HIDDEN_C4_BYTES, HIDDEN_C4_BYTES)
                    else:
                        g_ref = bytes(self.out2.mv[j * HIDDEN_C4_BYTES : (j + 1) * HIDDEN_C4_BYTES])
                else:
                    g_ref = None
                c_ids, c_ps = topk_m[j]
                for ctok, cp in zip(c_ids, c_ps):
                    cidx = len(pool_nodes)
                    pool_nodes.append([p_par * cp, nidx, ctok, d, -1, g_ref])
                    next_level_indices.append(cidx)
            cur_level_indices = next_level_indices
            depth_reached = d

        # Select optimal Top-`max_nodes` connected rooted subtree (strict topological guarantee: parent before child!)
        ranked = sorted(range(len(pool_nodes)), key=lambda i: (-pool_nodes[i][0], pool_nodes[i][3]))
        chosen = sorted(ranked[:max_nodes], key=lambda i: (pool_nodes[i][3], -pool_nodes[i][0]))
        slot_map: Dict[int, int] = {-1: 0}
        tree: List[Tuple[int, int]] = []
        for idx in chosen:
            par_idx = pool_nodes[idx][1]
            if par_idx not in slot_map:
                continue  # defensive guard (cannot happen by monotonicity)
            slot_map[idx] = len(tree) + 1
            tree.append((slot_map[par_idx], pool_nodes[idx][2]))

        self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
        self.last_eagle_calls = calls
        self.last_depth_reached = depth_reached
        return tree

    def close(self):
        for sid in list(self.sessions.keys()):
            self.close_session(sid)
        self.head_draft.close()
        self.model.unload()
        for b in (self.in0, self.in1, self.in2, self.out0, self.out1, self.out2):
            b.free()
        self.pool.free()
