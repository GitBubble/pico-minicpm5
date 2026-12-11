#!/usr/bin/env python3
"""Gate-1 Strict 11-Prompt Held-Out Oracle Evaluator for 1-Layer EAGLE-3 + 30K Draft Vocab.

Measures REAL sequential EAGLE inference with real EAGLE KV cache across prefill +
verify accept/reject rollbacks — ZERO oracle cheating! Always verifies losslessly against
MiniCPM5-1B's TRUE full-130,560 greedy targets!

Evaluates 3 hardware fidelity tiers:
  1. fp16_eagle__fp16_130k  : upper bound (full 130,560 vocab)
  2. fp16_eagle__fp16_30k   : isolates 30,720 draft vocab impact
  3. w4_eagle_s8kv__w4_30k  : EXACT SS928V100 Silicon Simulation
       - Lloyd-Max W4-PLUT on all EAGLE linear projections
       - Per-head S8 KV quantization on EAGLE's 1-layer KV cache
       - Lloyd-Max W4-PLUT on the 30,720-vocab draft head

Evaluates 4 drafting strategies (all <= 7 candidate nodes into verify_b8):
  - chain_k4          (4 serial EAGLE steps, 4 nodes)
  - chain_k5          (5 serial EAGLE steps, 5 nodes)
  - tree_4step_7node  (dynamic EAGLE-2 tree, B<=2 frontier/step across 4 steps -> 7 nodes)
  - tree_5step_7node  (dynamic EAGLE-2 tree, B<=2 frontier/step across 5 steps -> 7 nodes)

Verified SS928V100 silicon timings:
  V1K_MS = 86.2, V4K_MS = 130.7
  1-layer EAGLE W4 = 2.2 ms/step, 30K W4 Head = 2.4 ms/step, CPU glue = 0.7 ms/step
  -> 5.3 ms/draft step (4 steps = 21.2 ms -> 1K=107.4 ms, 4K=151.9 ms;
                        5 steps = 26.5 ms -> 1K=112.7 ms, 4K=157.2 ms)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eagle_model import Eagle1LayerDrafter, rms_norm_w
from fast_minicpm5 import FastMiniCPM5, MODEL_DIR, format_chat_prompt

_WORK_DIR = Path(os.environ.get("PICO_EAGLE_WORK_DIR", "work/eagle"))
DEFAULT_CKPT = _WORK_DIR / "eagle1l_minicpm5.pt"
DEFAULT_VOCAB = _WORK_DIR / "draft_vocab_ids_30720.npy"
DEFAULT_OUT = _WORK_DIR / "eagle1l_oracle_eval.json"
DEFAULT_ROLLOUT_CACHE = _WORK_DIR / "heldout_rollouts_cache.pt"
MEDUSA_V2_EVAL = _WORK_DIR / "medusa5_oracle_eval_v2.json"

V1K_MS = 86.2
V4K_MS = 130.7
EAGLE_STEP_MS = 5.3  # 2.2 ms 1-layer W4 + 2.4 ms 30K W4 head + 0.7 ms CPU glue

PLUT_16 = np.array(
    [-127, -74, -49, -33, -22, -14, -8, -2, 3, 9, 15, 23, 34, 48, 70, 111],
    dtype=np.float32,
)


def quantize_w4_plut_cpu_np(w_tensor: torch.Tensor, n_iters: int = 3) -> tuple[torch.Tensor, float]:
    """Exact per-row Lloyd-Max W4-PLUT 3-iter coordinate descent quantization on CPU FP32."""
    w = w_tensor.detach().cpu().float().numpy()
    mids = 0.5 * (PLUT_16[:-1] + PLUT_16[1:])
    scale = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / 127.0, 1e-8)
    for _ in range(n_iters):
        q = PLUT_16[np.searchsorted(mids, w / scale)]
        denom = np.maximum(np.sum(q * q, axis=1, keepdims=True), 1e-8)
        numer = np.sum(w * q, axis=1, keepdims=True)
        scale = np.maximum(numer / denom, 1e-8)
    wq = q * scale
    cos = float(
        np.sum(w.astype(np.float64) * wq.astype(np.float64))
        / (
            np.sqrt(
                np.sum(w.astype(np.float64) ** 2) * np.sum(wq.astype(np.float64) ** 2)
            )
            + 1e-12
        )
    )
    return torch.from_numpy(wq).to(device=w_tensor.device, dtype=w_tensor.dtype), cos


def make_w4_eagle(model: Eagle1LayerDrafter) -> tuple[Eagle1LayerDrafter, dict]:
    m_w4 = copy.deepcopy(model)
    per_layer = {}
    for name, p in m_w4.named_parameters():
        if p.ndim == 2:
            wq, c = quantize_w4_plut_cpu_np(p.data, n_iters=3)
            p.data.copy_(wq)
            per_layer[name] = round(c, 6)
    summary = {
        "mean_w4_cos": round(float(np.mean(list(per_layer.values()))), 6),
        "min_w4_cos": round(float(min(per_layer.values())), 6),
        "per_layer": per_layer,
    }
    return m_w4, summary


@torch.inference_mode()
def draft_topk_probs(
    hs: torch.Tensor,
    final_norm_w: torch.Tensor,
    head_w: torch.Tensor,
    vocab_map: Optional[torch.Tensor],
    topk: int = 4,
) -> tuple[list[list[int]], list[list[float]]]:
    """Return top-k (full_token_ids, probabilities) for hs [B, H]."""
    u = rms_norm_w(hs, final_norm_w, 1e-6)
    logits = F.linear(u.to(head_w.dtype), head_w).float()
    probs = F.softmax(logits, dim=-1)
    tp, ti = torch.topk(probs, k=topk, dim=-1)
    if vocab_map is not None:
        ti = vocab_map[ti]
    return ti.cpu().tolist(), tp.cpu().tolist()


def count_tree_accepted(
    children_map: dict[int, list[tuple[int, int]]],
    G: list[int],
    t: int,
    seq_len: int,
) -> int:
    """Lossless full-130,560 greedy tree verification (returns # accepted draft tokens)."""
    cur = 0
    accepted = 0
    while True:
        pos = t + 1 + accepted
        if pos >= seq_len - 1:
            break
        target_tok = G[pos]
        matched_child = None
        for child_id, tok_id in children_map.get(cur, ()):
            if tok_id == target_tok:
                matched_child = child_id
                break
        if matched_child is None:
            break
        cur = matched_child
        accepted += 1
    return accepted


@torch.inference_mode()
def draft_chain_real_kv(
    eagle: Eagle1LayerDrafter,
    h_anchor: torch.Tensor,
    e_anchor: torch.Tensor,
    pos_anchor: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    head_w: torch.Tensor,
    vocab_map: Optional[torch.Tensor],
    k_steps: int,
    k_scales: Optional[torch.Tensor],
    v_scales: Optional[torch.Tensor],
    device: torch.device,
) -> tuple[dict[int, list[tuple[int, int]]], torch.Tensor, torch.Tensor]:
    """Run K serial EAGLE chain steps with real KV cache. Returns (children_map, k_root, v_root)."""
    children_map: dict[int, list[tuple[int, int]]] = {0: []}

    # Step 0: real (h_anchor, e_anchor) at pos_anchor
    pos_t = torch.tensor([pos_anchor], device=device, dtype=torch.long)
    h_cur, k_root, v_root = eagle.forward_kv(
        h_anchor, e_anchor, pos_t, k_cache, v_cache, k_scales=k_scales, v_scales=v_scales
    )
    toks, _ = draft_topk_probs(h_cur[:, 0, :], final_norm_w, head_w, vocab_map, topk=1)
    d_tok = toks[0][0]
    children_map[0].append((1, d_tok))
    children_map[1] = []

    k_tmp = torch.cat([k_cache, k_root], dim=2)
    v_tmp = torch.cat([v_cache, v_root], dim=2)

    for step in range(1, k_steps):
        e_in = F.embedding(
            torch.tensor([[d_tok]], device=device, dtype=torch.long), embed_w
        ).float()
        pos_s = torch.tensor([pos_anchor + step], device=device, dtype=torch.long)
        h_cur, k_new, v_new = eagle.forward_kv(
            h_cur, e_in, pos_s, k_tmp, v_tmp, k_scales=k_scales, v_scales=v_scales
        )
        k_tmp = torch.cat([k_tmp, k_new], dim=2)
        v_tmp = torch.cat([v_tmp, v_new], dim=2)

        toks, _ = draft_topk_probs(h_cur[:, 0, :], final_norm_w, head_w, vocab_map, topk=1)
        d_tok = toks[0][0]
        children_map[step].append((step + 1, d_tok))
        children_map[step + 1] = []

    return children_map, k_root, v_root


@torch.inference_mode()
def draft_eagle2_tree_real_kv(
    eagle: Eagle1LayerDrafter,
    h_anchor: torch.Tensor,
    e_anchor: torch.Tensor,
    pos_anchor: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    head_w: torch.Tensor,
    vocab_map: Optional[torch.Tensor],
    n_steps: int,
    max_nodes: int,
    frontier_width: int,
    k_scales: Optional[torch.Tensor],
    v_scales: Optional[torch.Tensor],
    device: torch.device,
) -> tuple[dict[int, list[tuple[int, int]]], torch.Tensor, torch.Tensor]:
    """Dynamic EAGLE-2 tree drafting across `n_steps` serial steps (B<=frontier_width per step)
    pruned to the exact top-`max_nodes` connected tree (<= 7 nodes for verify_b8).
    """
    S_past = k_cache.shape[2]

    # Step 0: real root at pos_anchor
    pos0 = torch.tensor([pos_anchor], device=device, dtype=torch.long)
    h_root, k_root, v_root = eagle.forward_kv(
        h_anchor, e_anchor, pos0, k_cache, v_cache, k_scales=k_scales, v_scales=v_scales
    )
    ids0, probs0 = draft_topk_probs(h_root[:, 0, :], final_norm_w, head_w, vocab_map, topk=4)

    # Candidate tree pool: list of dicts
    # node 0 is implicit root; candidate indices start at 1
    # Each node tracks its parent candidate id, token_id, depth, cum_prob, parent_h, and
    # the list of draft KV indices (relative to draft_k_pool) along its ancestor path!
    draft_k_pool = [k_root]  # index 0 = root KV at pos_anchor
    draft_v_pool = [v_root]

    candidates = []
    depth_nodes: dict[int, list[int]] = {1: []}
    next_cid = 1

    for tok_id, p in zip(ids0[0], probs0[0]):
        cid = next_cid
        next_cid += 1
        candidates.append({
            "cid": cid,
            "parent_cid": 0,
            "tok": int(tok_id),
            "depth": 1,
            "cum_p": float(p),
            "parent_h": h_root,          # [1, 1, H]
            "anc_kv_idxs": [0],          # attends to past + draft_k_pool[0] + self
        })
        depth_nodes[1].append(cid)

    # Steps 1 .. n_steps-1: expand top-`frontier_width` highest-cum_p nodes from current depth
    for step in range(1, n_steps):
        prev_cids = depth_nodes.get(step, [])
        if not prev_cids:
            break
        # Pick top `frontier_width` nodes at depth=step by cum_p
        prev_cids_sorted = sorted(prev_cids, key=lambda c: -candidates[c - 1]["cum_p"])
        frontier = [candidates[c - 1] for c in prev_cids_sorted[:frontier_width]]
        Bf = len(frontier)

        # Build batched inputs [1, Bf, H] with EXACT tree attention mask over [past | draft_k_pool | Bf_new]!
        # Using B=1 and S_new=Bf mirrors exact SS928V100 single-call batch-2 tree attention!
        h_in = torch.cat([nd["parent_h"] for nd in frontier], dim=1)  # [1, Bf, H]
        e_in = F.embedding(
            torch.tensor([[nd["tok"] for nd in frontier]], device=device, dtype=torch.long),
            embed_w,
        ).float()  # [1, Bf, H]
        pos_s = torch.full((Bf,), pos_anchor + step, device=device, dtype=torch.long)

        k_draft_cat = torch.cat(draft_k_pool, dim=2)  # [1, 2, N_pool, D]
        v_draft_cat = torch.cat(draft_v_pool, dim=2)
        k_ctx = torch.cat([k_cache, k_draft_cat], dim=2)
        v_ctx = torch.cat([v_cache, v_draft_cat], dim=2)
        N_pool = k_draft_cat.shape[2]

        # Explicit tree attention mask [1, 1, Bf, S_past + N_pool + Bf]
        mask = torch.zeros((1, 1, Bf, S_past + N_pool + Bf), dtype=torch.bool, device=device)
        mask[:, :, :, :S_past] = True
        for bi, nd in enumerate(frontier):
            for kv_i in nd["anc_kv_idxs"]:
                mask[0, 0, bi, S_past + kv_i] = True
            mask[0, 0, bi, S_past + N_pool + bi] = True  # self-attention only (no sibling leak!)

        h_out, k_new, v_new = eagle.forward_kv(
            h_in, e_in, pos_s, k_ctx, v_ctx, attn_mask=mask, k_scales=k_scales, v_scales=v_scales
        )
        ids_s, probs_s = draft_topk_probs(h_out[0], final_norm_w, head_w, vocab_map, topk=3)

        depth_nodes[step + 1] = []
        for bi, nd in enumerate(frontier):
            kv_idx = len(draft_k_pool)
            draft_k_pool.append(k_new[:, :, bi : bi + 1, :])
            draft_v_pool.append(v_new[:, :, bi : bi + 1, :])
            h_nd = h_out[:, bi : bi + 1, :]
            anc = nd["anc_kv_idxs"] + [kv_idx]
            for tok_id, p in zip(ids_s[bi], probs_s[bi]):
                cid = next_cid
                next_cid += 1
                candidates.append({
                    "cid": cid,
                    "parent_cid": nd["cid"],
                    "tok": int(tok_id),
                    "depth": step + 1,
                    "cum_p": nd["cum_p"] * float(p),
                    "parent_h": h_nd,
                    "anc_kv_idxs": anc,
                })
                depth_nodes[step + 1].append(cid)

    # Select exact top-`max_nodes` nodes by (-cum_p, depth, cid) -> guaranteed valid rooted tree!
    ranked = sorted(candidates, key=lambda nd: (-nd["cum_p"], nd["depth"], nd["cid"]))
    selected = ranked[:max_nodes]
    selected_cids = {nd["cid"] for nd in selected}

    # Build clean children_map using 1..len(selected) node IDs
    cid_to_nid = {0: 0}
    children_map: dict[int, list[tuple[int, int]]] = {0: []}
    # Sort by depth so parent is always registered before child
    for nd in sorted(selected, key=lambda x: (x["depth"], -x["cum_p"])):
        if nd["parent_cid"] not in cid_to_nid:
            continue
        nid = len(cid_to_nid)
        cid_to_nid[nd["cid"]] = nid
        p_nid = cid_to_nid[nd["parent_cid"]]
        children_map.setdefault(p_nid, []).append((nid, nd["tok"]))
        children_map[nid] = []

    return children_map, k_root, v_root


@torch.inference_mode()
def eval_strategy_real_kv(
    rollouts: list[dict],
    eagle: Eagle1LayerDrafter,
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    head_w: torch.Tensor,
    vocab_map: Optional[torch.Tensor],
    strategy: str,
    k_scales: Optional[torch.Tensor],
    v_scales: Optional[torch.Tensor],
    device: torch.device,
) -> dict:
    if strategy == "chain_k4":
        n_draft_steps = 4
        frontier_w = 1
    elif strategy == "chain_k5":
        n_draft_steps = 5
        frontier_w = 1
    elif strategy == "tree_3step_7node":
        n_draft_steps = 3
        frontier_w = 2
    elif strategy == "tree_4step_7node":
        n_draft_steps = 4
        frontier_w = 2
    elif strategy == "tree_4step_B3_7node":
        n_draft_steps = 4
        frontier_w = 3
    elif strategy == "tree_5step_7node":
        n_draft_steps = 5
        frontier_w = 2
    else:
        raise ValueError(strategy)

    draft_ms = n_draft_steps * EAGLE_STEP_MS
    cycle_ms_1k = V1K_MS + draft_ms
    cycle_ms_4k = V4K_MS + draft_ms

    per_prompt = []
    cat_stats: dict[str, dict] = {}
    global_acc_hist = [0] * 8

    for rec in rollouts:
        name = rec["name"]
        cat = rec["category"]
        X = rec["X"]
        G = rec["G"]
        H = rec["H"]  # [L, H] fp16 CPU
        p_len = rec["prompt_len"]
        L = len(X)

        H_dev = H.to(device=device, dtype=torch.float32)
        X_dev = torch.tensor(X, device=device, dtype=torch.long)

        # 1. REAL EAGLE Prefill on prefix positions 0 .. p_len - 2
        t = p_len - 1
        h_pref = H_dev[:t].unsqueeze(0)  # [1, p_len-1, H]
        e_pref = F.embedding(X_dev[1 : t + 1], embed_w).float().unsqueeze(0)
        pos_pref = torch.arange(t, device=device, dtype=torch.long)
        _, eagle_k, eagle_v = eagle.forward_kv(
            h_pref, e_pref, pos_pref, k_scales=k_scales, v_scales=v_scales
        )
        assert eagle_k.shape[2] == t

        steps = 0
        total_committed = 0

        while t < L - 1:
            steps += 1
            h_anc = H_dev[t : t + 1].unsqueeze(0)  # [1, 1, H]
            e_anc = F.embedding(X_dev[t + 1 : t + 2], embed_w).float().unsqueeze(0)

            if strategy in ("chain_k4", "chain_k5"):
                children_map, k_root, v_root = draft_chain_real_kv(
                    eagle, h_anc, e_anc, t, eagle_k, eagle_v,
                    embed_w, final_norm_w, head_w, vocab_map,
                    k_steps=n_draft_steps, k_scales=k_scales, v_scales=v_scales, device=device,
                )
            else:
                children_map, k_root, v_root = draft_eagle2_tree_real_kv(
                    eagle, h_anc, e_anc, t, eagle_k, eagle_v,
                    embed_w, final_norm_w, head_w, vocab_map,
                    n_steps=n_draft_steps, max_nodes=7, frontier_width=frontier_w,
                    k_scales=k_scales, v_scales=v_scales, device=device,
                )

            # Lossless verification against TRUE full-130,560 greedy targets G!
            acc = count_tree_accepted(children_map, G, t, L)
            committed = min(1 + acc, L - 1 - t)
            total_committed += committed
            global_acc_hist[min(acc, 7)] += 1

            # REAL EAGLE KV cache update:
            # Position `t` already used real (H[t], X[t+1]) -> commit (k_root, v_root)!
            eagle_k = torch.cat([eagle_k, k_root], dim=2)
            eagle_v = torch.cat([eagle_v, v_root], dim=2)

            # For accepted positions t+1 .. t+committed-1: roll back speculative KVs and
            # populate exact real KVs from newly verified (H[j], X[j+1])!
            if committed > 1 and (t + committed) < L - 1:
                h_catch = H_dev[t + 1 : t + committed].unsqueeze(0)
                e_catch = F.embedding(X_dev[t + 2 : t + committed + 1], embed_w).float().unsqueeze(0)
                pos_catch = torch.arange(t + 1, t + committed, device=device, dtype=torch.long)
                _, k_catch, v_catch = eagle.forward_kv(
                    h_catch, e_catch, pos_catch, eagle_k, eagle_v,
                    k_scales=k_scales, v_scales=v_scales,
                )
                eagle_k = torch.cat([eagle_k, k_catch], dim=2)
                eagle_v = torch.cat([eagle_v, v_catch], dim=2)

            t += committed
            if t < L - 1:
                assert eagle_k.shape[2] == t, f"KV cache sync mismatch: {eagle_k.shape[2]} != {t}"

        e_tok = total_committed / max(steps, 1)
        per_prompt.append({
            "name": name,
            "category": cat,
            "gen_tokens": total_committed,
            "steps": steps,
            "e_tok_per_step": round(e_tok, 4),
            "tps_1k": round(e_tok / (cycle_ms_1k / 1000.0), 2),
            "tps_4k": round(e_tok / (cycle_ms_4k / 1000.0), 2),
        })
        cs = cat_stats.setdefault(cat, {"tokens": 0, "steps": 0})
        cs["tokens"] += total_committed
        cs["steps"] += steps

    tot_tok = sum(p["gen_tokens"] for p in per_prompt)
    tot_steps = sum(p["steps"] for p in per_prompt)
    micro_e = tot_tok / max(tot_steps, 1)
    macro_e = float(np.mean([p["e_tok_per_step"] for p in per_prompt]))

    by_cat = {}
    for cat, cs in cat_stats.items():
        ce = cs["tokens"] / max(cs["steps"], 1)
        by_cat[cat] = {
            "e_tok_per_step": round(ce, 4),
            "tps_1k": round(ce / (cycle_ms_1k / 1000.0), 2),
            "tps_4k": round(ce / (cycle_ms_4k / 1000.0), 2),
        }

    return {
        "strategy": strategy,
        "n_draft_steps": n_draft_steps,
        "draft_ms": round(draft_ms, 2),
        "cycle_ms_1k": round(cycle_ms_1k, 2),
        "cycle_ms_4k": round(cycle_ms_4k, 2),
        "micro_e_tok_per_step": round(micro_e, 4),
        "macro_e_tok_per_step": round(macro_e, 4),
        "tps_1k": round(micro_e / (cycle_ms_1k / 1000.0), 2),
        "tps_4k": round(micro_e / (cycle_ms_4k / 1000.0), 2),
        "accept_hist_0_to_7": global_acc_hist,
        "by_category": by_cat,
        "per_prompt": per_prompt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rollout_cache", type=Path, default=DEFAULT_ROLLOUT_CACHE)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps")

    print(f"Loading FastMiniCPM5 weights from {MODEL_DIR}...", flush=True)
    fm = FastMiniCPM5(MODEL_DIR, device="mps", dtype=torch.bfloat16)

    print(f"Loading cached 11 held-out greedy rollouts from {args.rollout_cache}...", flush=True)
    rollouts = torch.load(str(args.rollout_cache), map_location="cpu", weights_only=False)
    assert len(rollouts) == 11

    print(f"Loading 30,720 draft vocab from {args.vocab}...", flush=True)
    draft_vocab_np = np.load(str(args.vocab)).astype(np.int64)
    assert draft_vocab_np.shape == (30720,)
    draft_vocab_t = torch.from_numpy(draft_vocab_np).to(device=device, dtype=torch.long)

    print(f"Loading EAGLE-1L checkpoint {args.ckpt}...", flush=True)
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    eagle_fp = Eagle1LayerDrafter(
        hidden_size=cfg["hidden_size"],
        inter_size=cfg["inter_size"],
        num_q_heads=cfg["num_q_heads"],
        num_kv_heads=cfg["num_kv_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_theta=cfg["rope_theta"],
        dropout=0.0,
    ).to(device=device, dtype=torch.float32)
    eagle_fp.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    eagle_fp.eval()

    k_scales = ckpt["eagle_k_scales"].to(device=device, dtype=torch.float32)
    v_scales = ckpt["eagle_v_scales"].to(device=device, dtype=torch.float32)
    print(f"  Calibrated S8 KV scales: k={k_scales.cpu().tolist()}, v={v_scales.cpu().tolist()}", flush=True)

    # Prepare draft heads: FP16 130K, FP16 30K, W4-PLUT 30K
    lm_head_130k_fp16 = fm.lm_head_weight.to(torch.float16)
    lm_head_30k_fp16 = fm.lm_head_weight[draft_vocab_t].contiguous().to(torch.float16)

    print("Quantizing 30,720-vocab draft head with exact Lloyd-Max W4-PLUT...", flush=True)
    lm_head_30k_w4, head_30k_w4_cos = quantize_w4_plut_cpu_np(lm_head_30k_fp16, n_iters=3)
    print(f"  30K draft head W4-PLUT cosine = {head_30k_w4_cos:.6f}", flush=True)

    print("Quantizing EAGLE-1L linear projections with exact Lloyd-Max W4-PLUT...", flush=True)
    eagle_w4, eagle_w4_summary = make_w4_eagle(eagle_fp)
    eagle_w4.eval()
    print(
        f"  EAGLE-1L W4-PLUT mean_cos={eagle_w4_summary['mean_w4_cos']:.6f}, "
        f"min_cos={eagle_w4_summary['min_w4_cos']:.6f}",
        flush=True,
    )
    for k, v in eagle_w4_summary["per_layer"].items():
        print(f"    {k:28s}: w_cos={v:.6f}", flush=True)

    embed_w = fm.embed_weight
    final_norm_w = fm.final_norm_weight.float()

    strategies = [
        "chain_k4",
        "chain_k5",
        "tree_3step_7node",
        "tree_4step_7node",
        "tree_4step_B3_7node",
        "tree_5step_7node",
    ]
    tiers = [
        ("fp16_eagle__fp16_130k", eagle_fp, lm_head_130k_fp16, None, None, None),
        ("fp16_eagle__fp16_30k", eagle_fp, lm_head_30k_fp16, draft_vocab_t, None, None),
        ("w4_eagle_s8kv__w4_30k", eagle_w4, lm_head_30k_w4, draft_vocab_t, k_scales, v_scales),
    ]

    all_results = {
        "ckpt": str(args.ckpt),
        "arch": ckpt.get("arch", "eagle_1layer_v1"),
        "ckpt_epoch": ckpt.get("epoch"),
        "draft_vocab_size": 30720,
        "head_30k_w4_plut_cos": round(head_30k_w4_cos, 6),
        "eagle_w4_plut": eagle_w4_summary,
        "eagle_k_scales": [round(float(x), 6) for x in k_scales.cpu().tolist()],
        "eagle_v_scales": [round(float(x), 6) for x in v_scales.cpu().tolist()],
        "silicon_timings_ms": {
            "V1K_MS": V1K_MS,
            "V4K_MS": V4K_MS,
            "EAGLE_STEP_MS": EAGLE_STEP_MS,
            "CYCLE_4STEP_1K_MS": round(V1K_MS + 4 * EAGLE_STEP_MS, 2),
            "CYCLE_4STEP_4K_MS": round(V4K_MS + 4 * EAGLE_STEP_MS, 2),
            "CYCLE_5STEP_1K_MS": round(V1K_MS + 5 * EAGLE_STEP_MS, 2),
            "CYCLE_5STEP_4K_MS": round(V4K_MS + 5 * EAGLE_STEP_MS, 2),
        },
        "evaluations": {},
    }

    for tier_name, em, hw, vmap, ks, vs in tiers:
        print(f"\n==================== {tier_name} ====================", flush=True)
        tier_res = {}
        for strat in strategies:
            res = eval_strategy_real_kv(
                rollouts, em, embed_w, final_norm_w, hw, vmap, strat, ks, vs, device
            )
            tier_res[strat] = res
            cats = " | ".join(
                f"{c}={v['e_tok_per_step']:.2f} ({v['tps_1k']:.1f})"
                for c, v in res["by_category"].items()
            )
            print(
                f"  {strat:17s}: E[tok]={res['micro_e_tok_per_step']:.3f} "
                f"(macro={res['macro_e_tok_per_step']:.3f}) | "
                f"1K={res['tps_1k']:5.2f} tok/s, 4K={res['tps_4k']:5.2f} tok/s | "
                f"hist={res['accept_hist_0_to_7'][:6]} || {cats}",
                flush=True,
            )
        all_results["evaluations"][tier_name] = tier_res

    # Side-by-side comparison vs Medusa V2b on the exact silicon tier (w4_eagle_s8kv__w4_30k)
    if MEDUSA_V2_EVAL.exists():
        m2 = json.loads(MEDUSA_V2_EVAL.read_text())
        m2_best = m2["evaluations"]["w4_head__w4_medusa"]["1pass_tree"]
        m2_map = {p["name"]: p for p in m2_best["per_prompt"]}
        e_best_key = max(
            strategies,
            key=lambda s: all_results["evaluations"]["w4_eagle_s8kv__w4_30k"][s]["tps_1k"],
        )
        e_best = all_results["evaluations"]["w4_eagle_s8kv__w4_30k"][e_best_key]
        print(
            f"\n=== SILICON COMPARISON: EAGLE-1L ({e_best_key}, w4_eagle_s8kv__w4_30k) vs Medusa V2b (1pass_tree, w4_head__w4_medusa) ===",
            flush=True,
        )
        print(
            f"{'Prompt':14s} {'Cat':9s} | {'Medusa E':>8s} {'Med 1K':>7s} | "
            f"{'EAGLE E':>8s} {'EAG 1K':>7s} {'EAG 4K':>7s} | {'Delta 1K':>8s}",
            flush=True,
        )
        print("-" * 82, flush=True)
        for p in e_best["per_prompt"]:
            mp = m2_map[p["name"]]
            d1k = p["tps_1k"] - mp["tps_1k"]
            print(
                f"{p['name']:14s} {p['category']:9s} | {mp['e_tok_per_step']:8.3f} {mp['tps_1k']:7.2f} | "
                f"{p['e_tok_per_step']:8.3f} {p['tps_1k']:7.2f} {p['tps_4k']:7.2f} | {d1k:+7.2f}",
                flush=True,
            )
        print("-" * 82, flush=True)
        print(
            f"{'MICRO AVG':14s} {'ALL':9s} | {m2_best['micro_e_tok_per_step']:8.3f} {m2_best['tps_1k']:7.2f} | "
            f"{e_best['micro_e_tok_per_step']:8.3f} {e_best['tps_1k']:7.2f} {e_best['tps_4k']:7.2f} | "
            f"{e_best['tps_1k'] - m2_best['tps_1k']:+7.2f}",
            flush=True,
        )
        print(
            f"{'MACRO AVG':14s} {'ALL':9s} | {m2_best['macro_e_tok_per_step']:8.3f} {'-':>7s} | "
            f"{e_best['macro_e_tok_per_step']:8.3f} {'-':>7s} {'-':>7s} | {'-':>8s}",
            flush=True,
        )

    all_results["eval_wall_sec"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved Gate-1 Oracle evaluation to {args.out} ({all_results['eval_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
