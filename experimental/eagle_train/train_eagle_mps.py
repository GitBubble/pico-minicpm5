#!/usr/bin/env python3
"""Train 100% SS928V100 NPU-Native 1-Layer EAGLE-3 Drafter (Eagle1LayerDrafter) on M5 Max MPS.

Features:
  - Warm-starts the 1-Layer GQA(16/2) Transformer block directly from MiniCPM5 Layer 23.
  - Parallel K=4 EAGLE-3 Training-Time Test (TTT) forward verified < 1e-4 vs sequential KV rollout.
  - Exact on-the-fly 30,720-vocab Teacher Soft-KL (0.75 * KL + 0.25 * CE on in-vocab targets,
    1.0 * KL on OOV targets) with memory-safe analytic lm_head_30k backward.
  - Step weights [1.0, 0.85, 0.70, 0.55] across k=0,1,2,3.
  - Light post-final-norm SmoothL1+Cosine feature anchor (0.15) + gentle RMS norm anchor
    keeping ||h_out|| ~ 60 (rms ~ 1.55) so W4-PLUT weights & S8 KV stay ultra-clean.
  - Calibrates per-head S8 KV scales (eagle_k_scales, eagle_v_scales) and embeds them in checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eagle_model import Eagle1LayerDrafter, build_ttt_attn_mask, rms_norm_w
from fast_minicpm5 import MODEL_DIR

_WORK_DIR = Path(os.environ.get("PICO_EAGLE_WORK_DIR", "work/eagle"))
DEFAULT_DATA = _WORK_DIR / "data" / "eagle_dataset.pt"
DEFAULT_VOCAB = _WORK_DIR / "draft_vocab_ids_30720.npy"
DEFAULT_OUT = _WORK_DIR / "eagle1l_minicpm5.pt"
DEFAULT_LOG = _WORK_DIR / "train_history_eagle1l.json"

PLUT_16 = np.array(
    [-127, -74, -49, -33, -22, -14, -8, -2, 3, 9, 15, 23, 34, 48, 70, 111],
    dtype=np.float32,
)


class Analytic30KDistill(torch.autograd.Function):
    """Exact full-30,720-vocab Teacher Soft-KL + in-vocab CE with memory-safe analytic backward."""

    @staticmethod
    def forward(
        ctx,
        u_pred: torch.Tensor,
        u_tgt: torch.Tensor,
        lm_head_30k: torch.Tensor,
        y_draft: torch.Tensor,
        w_kl: float,
        w_ce: float,
    ):
        N = u_pred.shape[0]
        with torch.no_grad():
            # Teacher 30K distribution
            t_logits = F.linear(u_tgt.to(lm_head_30k.dtype), lm_head_30k).float()
            t_log_probs = F.log_softmax(t_logits, dim=-1)
            t_probs = t_log_probs.exp()
            del t_logits

            # Student 30K distribution
            s_logits = F.linear(u_pred.to(lm_head_30k.dtype), lm_head_30k).float()
            s_log_probs = F.log_softmax(s_logits, dim=-1)
            s_probs = s_log_probs.exp()
            del s_logits

            # KL(t_probs || s_probs) per sample
            kl_vec = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)

            in_vocab = y_draft >= 0
            y_safe = y_draft.clamp_min(0)
            ce_vec = -s_log_probs.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)

            # In-vocab: w_kl * KL + w_ce * CE; OOV: 1.0 * KL
            loss_vec = torch.where(in_vocab, w_kl * kl_vec + w_ce * ce_vec, kl_vec)
            loss = loss_vec.mean()
            kl_mean = kl_vec.mean()
            ce_mean = ce_vec[in_vocab].mean() if in_vocab.any() else torch.zeros_like(kl_mean)

            # Exact gradient dLoss / d(s_logits):
            #   in-vocab: (s_probs - w_kl * t_probs - w_ce * one_hot(y)) / N
            #   oov:      (s_probs - t_probs) / N
            # Reuse s_probs buffer in-place for peak memory efficiency
            eff_w_kl = torch.where(in_vocab, torch.full_like(kl_vec, w_kl), torch.ones_like(kl_vec))
            s_probs.sub_(t_probs.mul_(eff_w_kl.unsqueeze(-1)))
            if in_vocab.any():
                in_idx = torch.nonzero(in_vocab, as_tuple=False).squeeze(-1)
                s_probs[in_idx, y_safe[in_idx]] -= w_ce
            s_probs.div_(float(N))
            du = torch.matmul(s_probs.to(lm_head_30k.dtype), lm_head_30k).float()
            del s_probs, t_probs, t_log_probs, s_log_probs

        ctx.save_for_backward(du)
        return loss, ce_mean, kl_mean

    @staticmethod
    def backward(ctx, g_loss, g_ce, g_kl):
        (du,) = ctx.saved_tensors
        return g_loss * du, None, None, None, None, None


def verify_analytic_grad_once(device: torch.device):
    """Quick 1-second verification that Analytic30KDistill matches exact PyTorch autograd."""
    torch.manual_seed(7)
    N, H, V = 8, 32, 64
    u_pred = torch.randn(N, H, device=device, dtype=torch.float32, requires_grad=True)
    u_tgt = torch.randn(N, H, device=device, dtype=torch.float32)
    w = torch.randn(V, H, device=device, dtype=torch.float32) * 0.1
    y = torch.tensor([0, 5, -1, 12, 33, -1, 63, 2], device=device, dtype=torch.long)

    loss_a, _, _ = Analytic30KDistill.apply(u_pred, u_tgt, w, y, 0.75, 0.25)
    loss_a.backward()
    g_a = u_pred.grad.detach().clone()

    u_pred2 = u_pred.detach().clone().requires_grad_(True)
    t_lp = F.log_softmax(F.linear(u_tgt, w), dim=-1)
    t_p = t_lp.exp()
    s_lp = F.log_softmax(F.linear(u_pred2, w), dim=-1)
    kl = (t_p * (t_lp - s_lp)).sum(dim=-1)
    in_v = y >= 0
    ce = -s_lp.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    loss_ref = torch.where(in_v, 0.75 * kl + 0.25 * ce, kl).mean()
    loss_ref.backward()
    g_ref = u_pred2.grad.detach()

    diff = (g_a - g_ref).abs().max().item()
    assert diff < 1e-5, f"Analytic30KDistill gradcheck FAILED: {diff}"
    print(f"[GRADCHECK] Analytic30KDistill max_abs_diff={diff:.2e} -> PASS", flush=True)


@torch.inference_mode()
def check_eagle_w4_health_mps(model: Eagle1LayerDrafter, device: torch.device) -> dict:
    plut = torch.tensor(PLUT_16, device=device, dtype=torch.float32)
    mids = 0.5 * (plut[:-1] + plut[1:])
    per_layer = {}
    kurt_list = []
    for name, p in model.named_parameters():
        if p.ndim == 2:
            w = p.detach().float()
            scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
            for _ in range(3):
                idx = torch.bucketize(w / scale, mids)
                q = plut[idx]
                denom = (q * q).sum(dim=1, keepdim=True).clamp_min(1e-8)
                numer = (w * q).sum(dim=1, keepdim=True)
                scale = (numer / denom).clamp_min(1e-8)
            wq = q * scale
            cos = float(
                (w * wq).sum().item()
                / (math.sqrt(float((w * w).sum().item()) * float((wq * wq).sum().item())) + 1e-12)
            )
            per_layer[name] = round(cos, 6)
            mean = w.mean()
            std = w.std().clamp_min(1e-12)
            kurt = float((((w - mean) / std) ** 4).mean().item())
            kurt_list.append(kurt)
    min_name = min(per_layer, key=per_layer.get)
    return {
        "mean_w4_cos": round(float(np.mean(list(per_layer.values()))), 6),
        "min_w4_cos": per_layer[min_name],
        "min_w4_layer": min_name,
        "max_kurtosis": round(max(kurt_list), 3),
        "per_layer": per_layer,
    }


def collate_seq_batch(
    seq_ids: list[int],
    H_flat: torch.Tensor,
    X_flat: torch.Tensor,
    V_flat: torch.Tensor,
    seq_starts: np.ndarray,
    seq_lens: np.ndarray,
    device: torch.device,
):
    B = len(seq_ids)
    raw_max_L = max(int(seq_lens[s]) for s in seq_ids)
    # Snap to 4 fixed buckets (192, 256, 320, 384) to eliminate MPS allocator fragmentation!
    max_L = 384
    for bucket in (192, 256, 320, 384):
        if raw_max_L <= bucket:
            max_L = bucket
            break
    H_b = torch.zeros((B, max_L, 1536), dtype=torch.float32)
    X_b = torch.ones((B, max_L), dtype=torch.long)
    V_b = torch.zeros((B, max_L), dtype=torch.bool)
    for bi, sid in enumerate(seq_ids):
        st = int(seq_starts[sid])
        L = int(seq_lens[sid])
        H_b[bi, :L] = H_flat[st : st + L].float()
        X_b[bi, :L] = X_flat[st : st + L].long()
        V_b[bi, :L] = V_flat[st : st + L]
    return H_b.to(device), X_b.to(device), V_b.to(device)


def build_length_bucketed_batches(
    seq_pool: list[int],
    seq_lens: np.ndarray,
    batch_size: int,
    rng: random.Random,
) -> list[list[int]]:
    # Add small length jitter so batches stay diverse across epochs while minimizing padding
    keyed = [(int(seq_lens[s]) + rng.randint(-16, 16), rng.random(), s) for s in seq_pool]
    keyed.sort()
    ordered = [x[2] for x in keyed]
    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def evaluate_split(
    model: Eagle1LayerDrafter,
    seq_ids: list[int],
    H_flat: torch.Tensor,
    X_flat: torch.Tensor,
    V_flat: torch.Tensor,
    seq_starts: np.ndarray,
    seq_lens: np.ndarray,
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    lm_head_30k: torch.Tensor,
    lm_head_full: torch.Tensor,
    draft_vocab_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 12,
    k_steps: int = 4,
) -> dict:
    """Evaluate per-step k=0,1,2,3 Top-1/Top-2 accuracy against TRUE full-130,560 greedy targets!"""
    model.eval()
    top1 = [0] * k_steps
    top2 = [0] * k_steps
    tot = [0] * k_steps
    h_norms = []

    ordered = sorted(seq_ids, key=lambda s: int(seq_lens[s]))
    for st in range(0, len(ordered), batch_size):
        b_ids = ordered[st : st + batch_size]
        H_b, X_b, V_b = collate_seq_batch(b_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, device)
        B, T, _ = H_b.shape
        h_seq = H_b[:, :-1, :]
        e_seq = F.embedding(X_b[:, 1:], embed_w).float()
        outs = model.forward_ttt(h_seq, e_seq, k_steps=k_steps)

        # Target hidden states at i+1 for i=0..T-3 -> [B, T-2, 1536]
        H_tgt_all = H_b[:, 1:-1, :]
        S_eval = T - 2

        for k in range(k_steps):
            m_k = torch.zeros((B, S_eval), dtype=torch.bool, device=device)
            if S_eval > k:
                m_k[:, k:] = V_b[:, : S_eval - k]
            if not m_k.any():
                continue
            hp = outs[k][:, :-1, :][m_k]  # [N_k, 1536]
            ht = H_tgt_all[m_k]  # [N_k, 1536]
            if k == 0:
                h_norms.append(hp.norm(dim=-1).cpu())

            # TRUE full-130,560 MiniCPM5 greedy target token
            u_t = rms_norm_w(ht, final_norm_w, 1e-6)
            gt_full = F.linear(u_t.to(lm_head_full.dtype), lm_head_full).argmax(dim=-1)  # [N_k]

            # Student prediction from 30,720-vocab draft head -> mapped back to full token IDs!
            u_p = rms_norm_w(hp, final_norm_w, 1e-6)
            logits_30k = F.linear(u_p.to(lm_head_30k.dtype), lm_head_30k)
            t2_local = torch.topk(logits_30k, k=2, dim=-1).indices  # [N_k, 2]
            t2_full = draft_vocab_t[t2_local]  # [N_k, 2]

            n_k = int(gt_full.shape[0])
            tot[k] += n_k
            top1[k] += int((t2_full[:, 0] == gt_full).sum().item())
            top2[k] += int(((t2_full[:, 0] == gt_full) | (t2_full[:, 1] == gt_full)).sum().item())

    all_norms = torch.cat(h_norms, dim=0)
    out = {
        "n_seqs": len(seq_ids),
        "n_pos": tot[0],
        "h_out_norm_p50": round(float(all_norms.median().item()), 2),
        "h_out_norm_p95": round(float(torch.quantile(all_norms, 0.95).item()), 2),
    }
    p1 = []
    p2 = []
    for k in range(k_steps):
        a1 = top1[k] / max(tot[k], 1)
        a2 = top2[k] / max(tot[k], 1)
        out[f"k{k}_top1"] = round(a1, 4)
        out[f"k{k}_top2"] = round(a2, 4)
        p1.append(a1)
        p2.append(a2)

    # Expected accepted tokens proxy for 4-step EAGLE chain/tree
    e_chain = p1[0] * (1.0 + p1[1] * (1.0 + p1[2] * (1.0 + p1[3])))
    e_tree_proxy = (
        0.5 * p1[0] + 0.5 * p2[0]
        + p2[0] * (0.5 * p1[1] + 0.5 * p2[1])
        + p2[0] * p1[1] * (0.6 * p1[2] + 0.4 * p2[2])
        + p2[0] * p1[1] * p1[2] * p1[3]
    )
    out["e_chain_proxy"] = round(1.0 + e_chain, 4)
    out["score"] = round(0.55 * e_chain + 0.45 * e_tree_proxy, 5)
    return out


@torch.inference_mode()
def calibrate_s8_kv_scales(
    model: Eagle1LayerDrafter,
    seq_ids: list[int],
    H_flat: torch.Tensor,
    X_flat: torch.Tensor,
    V_flat: torch.Tensor,
    seq_starts: np.ndarray,
    seq_lens: np.ndarray,
    embed_w: torch.Tensor,
    device: torch.device,
    max_seqs: int = 128,
    percentile: float = 0.9995,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calibrate exact per-head S8 KV quantization scales (k_scales [2], v_scales [2])."""
    model.eval()
    k_abs_list = [[], []]
    v_abs_list = [[], []]
    chosen = seq_ids[:max_seqs]
    for st in range(0, len(chosen), 16):
        b_ids = chosen[st : st + 16]
        H_b, X_b, _ = collate_seq_batch(b_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, device)
        B, T, _ = H_b.shape
        h_seq = H_b[:, :-1, :]
        e_seq = F.embedding(X_b[:, 1:], embed_w).float()
        pos_ids = torch.arange(T - 1, device=device, dtype=torch.long)
        _, k_new, v_new = model.forward_kv(h_seq, e_seq, pos_ids)  # [B, 2, S, 128]
        for bi, sid in enumerate(b_ids):
            L = int(seq_lens[sid]) - 1
            for h_idx in range(2):
                k_abs_list[h_idx].append(k_new[bi, h_idx, :L, :].abs().reshape(-1).cpu())
                v_abs_list[h_idx].append(v_new[bi, h_idx, :L, :].abs().reshape(-1).cpu())

    k_scales = []
    v_scales = []
    for h_idx in range(2):
        ka = torch.cat(k_abs_list[h_idx], dim=0)
        va = torch.cat(v_abs_list[h_idx], dim=0)
        k_q = float(torch.quantile(ka, percentile).item())
        v_q = float(torch.quantile(va, percentile).item())
        k_scales.append(max(k_q / 127.0, 1e-6))
        v_scales.append(max(v_q / 127.0, 1e-6))
    return torch.tensor(k_scales, dtype=torch.float32), torch.tensor(v_scales, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--lr_fusion", type=float, default=1.2e-3)
    parser.add_argument("--lr_block", type=float, default=5.0e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.02)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--feat_weight", type=float, default=0.15)
    parser.add_argument("--norm_weight", type=float, default=0.15)
    parser.add_argument("--target_rms", type=float, default=1.55)
    parser.add_argument("--onpol_oversample", type=int, default=3)
    parser.add_argument("--k_steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--start_epoch", type=int, default=1)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps")

    verify_analytic_grad_once(device)

    t0 = time.time()
    print(f"Loading 30,720 draft vocab from {args.vocab}...", flush=True)
    draft_vocab_np = np.load(str(args.vocab)).astype(np.int64)
    assert draft_vocab_np.shape == (30720,)
    draft_vocab_t = torch.from_numpy(draft_vocab_np).to(device=device, dtype=torch.long)

    full_to_draft_np = np.full(130560, -1, dtype=np.int64)
    full_to_draft_np[draft_vocab_np] = np.arange(30720, dtype=np.int64)
    full_to_draft = torch.from_numpy(full_to_draft_np).to(device=device, dtype=torch.long)

    print(f"Loading frozen MiniCPM5 embeddings + final norm + lm_head from {MODEL_DIR}...", flush=True)
    with safe_open(str(MODEL_DIR / "model-00000-of-00001.safetensors"), framework="pt", device="cpu") as f:
        embed_w = f.get_tensor("model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        final_norm_w = f.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32)
        lm_head_full = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)
    lm_head_30k = lm_head_full[draft_vocab_t].contiguous()
    print(f"  lm_head_30k shape={tuple(lm_head_30k.shape)}, dtype={lm_head_30k.dtype}", flush=True)

    print(f"Loading EAGLE sequence dataset {args.data}...", flush=True)
    ds = torch.load(str(args.data), map_location="cpu", weights_only=False)
    H_flat = ds["H"]
    X_flat = ds["X"]
    V_flat = ds["VALID"]
    seq_starts = ds["seq_starts"].numpy()
    seq_lens = ds["seq_lens"].numpy()
    seq_is_onpol = ds["seq_is_onpol"].numpy()
    seq_is_val = ds["seq_is_val"].numpy()

    n_seqs = len(seq_lens)
    train_onpol_seqs = [i for i in range(n_seqs) if seq_is_onpol[i] and not seq_is_val[i]]
    train_tf_seqs = [i for i in range(n_seqs) if (not seq_is_onpol[i]) and not seq_is_val[i]]
    val_onpol_seqs = [i for i in range(n_seqs) if seq_is_onpol[i] and seq_is_val[i]]
    val_tf_seqs = [i for i in range(n_seqs) if (not seq_is_onpol[i]) and seq_is_val[i]]
    print(
        f"Loaded in {time.time() - t0:.1f}s | "
        f"train_onpol={len(train_onpol_seqs)} (x{args.onpol_oversample}), "
        f"train_tf={len(train_tf_seqs)}, val_onpol={len(val_onpol_seqs)}, val_tf={len(val_tf_seqs)}",
        flush=True,
    )

    # Build Eagle1LayerDrafter & warm-start from MiniCPM5 Layer 23
    model = Eagle1LayerDrafter(
        hidden_size=1536,
        inter_size=4608,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=5000000.0,
        dropout=args.dropout,
    )
    model.warm_start_from_minicpm5(MODEL_DIR, layer_idx=23)
    if args.resume is not None and args.resume.exists():
        rckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in rckpt["state_dict"].items()})
        print(f"Resumed Eagle1LayerDrafter weights from {args.resume} (epoch={rckpt.get('epoch')})", flush=True)
    model = model.to(device=device, dtype=torch.float32)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Eagle1LayerDrafter warm-started from Layer 23 | params={n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    # Differential LR: fresh fusion adapter vs warm-started Layer 23 Transformer block
    fusion_names = {"norm_h", "norm_e", "fc_h.weight", "fc_e.weight"}
    pg_fusion_decay, pg_fusion_nodecay = [], []
    pg_block_decay, pg_block_nodecay = [], []
    for name, p in model.named_parameters():
        is_fusion = name in fusion_names
        if p.ndim >= 2:
            (pg_fusion_decay if is_fusion else pg_block_decay).append(p)
        else:
            (pg_fusion_nodecay if is_fusion else pg_block_nodecay).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": pg_fusion_decay, "lr": args.lr_fusion, "base_lr": args.lr_fusion, "weight_decay": args.weight_decay},
            {"params": pg_fusion_nodecay, "lr": args.lr_fusion, "base_lr": args.lr_fusion, "weight_decay": 0.0},
            {"params": pg_block_decay, "lr": args.lr_block, "base_lr": args.lr_block, "weight_decay": args.weight_decay},
            {"params": pg_block_nodecay, "lr": args.lr_block, "base_lr": args.lr_block, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    epoch_seq_count = len(train_onpol_seqs) * args.onpol_oversample + len(train_tf_seqs)
    steps_per_epoch = math.ceil(epoch_seq_count / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(40, int(0.04 * total_steps))
    step_weights = [1.0, 0.85, 0.70, 0.55][: args.k_steps]
    print(
        f"Training config: epochs={args.epochs}, bs={args.batch_size}, steps/ep={steps_per_epoch}, "
        f"total_steps={total_steps}, warmup={warmup_steps}, lr_fusion={args.lr_fusion}, "
        f"lr_block={args.lr_block}, wd={args.weight_decay}, dropout={args.dropout}, "
        f"step_w={step_weights}, feat_w={args.feat_weight}, norm_w={args.norm_weight}",
        flush=True,
    )

    # Mask cache keyed by S to avoid recreating boolean masks every step
    mask_cache_by_S: dict[int, list[torch.Tensor]] = {}

    def get_masks(S: int) -> list[torch.Tensor]:
        if S not in mask_cache_by_S:
            mask_cache_by_S[S] = [build_ttt_attn_mask(S, k, device) for k in range(args.k_steps)]
            if len(mask_cache_by_S) > 64:
                mask_cache_by_S.clear()
                mask_cache_by_S[S] = [build_ttt_attn_mask(S, k, device) for k in range(args.k_steps)]
        return mask_cache_by_S[S]

    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_state = None
    history = []
    if args.resume is not None and args.log.exists():
        prev = json.loads(args.log.read_text())
        best_score = float(prev.get("best_score", -1.0))
        best_epoch = int(prev.get("best_epoch", 0))
        best_metrics = prev.get("best_metrics")
        history = list(prev.get("history", []))
    global_step = 0
    t_train0 = time.time()

    for ep_i in range(1, args.epochs + 1):
        epoch = args.start_epoch + ep_i - 1
        end_epoch = args.start_epoch + args.epochs - 1
        model.train()
        ep_t0 = time.time()

        ep_pool = train_tf_seqs + train_onpol_seqs * args.onpol_oversample
        batches = build_length_bucketed_batches(ep_pool, seq_lens, args.batch_size, rng)

        loss_acc = 0.0
        kl0_acc = 0.0
        ce0_acc = 0.0
        kl3_acc = 0.0
        n_batches = 0
        toks_processed = 0

        for b_ids in batches:
            # Cosine LR schedule with warmup
            if global_step < warmup_steps:
                lr_mult = (global_step + 1) / warmup_steps
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            H_b, X_b, V_b = collate_seq_batch(b_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, device)
            B, T, _ = H_b.shape
            S = T - 1
            S_eval = T - 2

            h_seq = H_b[:, :-1, :]
            e_seq = F.embedding(X_b[:, 1:], embed_w).float()
            H_tgt_all = H_b[:, 1:-1, :]
            Y_draft_all = full_to_draft[X_b[:, 2:]]  # [B, T-2], -1 if OOV

            optimizer.zero_grad(set_to_none=True)
            if not args.no_bf16:
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    outs = model.forward_ttt(h_seq, e_seq, k_steps=args.k_steps, masks_cache=get_masks(S))
            else:
                outs = model.forward_ttt(h_seq, e_seq, k_steps=args.k_steps, masks_cache=get_masks(S))

            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            for k in range(args.k_steps):
                m_k = torch.zeros((B, S_eval), dtype=torch.bool, device=device)
                if S_eval > k:
                    m_k[:, k:] = V_b[:, : S_eval - k]
                if not m_k.any():
                    continue

                hp = outs[k][:, :-1, :][m_k].float()
                ht = H_tgt_all[m_k]
                yd = Y_draft_all[m_k]

                u_p = rms_norm_w(hp, final_norm_w, 1e-6)
                u_t = rms_norm_w(ht, final_norm_w, 1e-6)

                distill_loss, ce_k, kl_k = Analytic30KDistill.apply(
                    u_p, u_t, lm_head_30k, yd, 0.75, 0.25
                )

                # Light post-final-norm SmoothL1 + Cosine feature anchor
                feat_loss = F.smooth_l1_loss(u_p.float(), u_t.float(), beta=0.5) + (
                    1.0 - F.cosine_similarity(u_p.float(), u_t.float(), dim=-1).mean()
                )
                # Gentle RMS norm anchor keeping ||h_out|| ~ 60 (rms ~ 1.55)
                h_rms = hp.float().pow(2).mean(dim=-1).add(1e-6).sqrt()
                norm_loss = F.smooth_l1_loss(
                    h_rms, torch.full_like(h_rms, args.target_rms), beta=0.25
                )

                lk = distill_loss + args.feat_weight * feat_loss + args.norm_weight * norm_loss
                total_loss = total_loss + step_weights[k] * lk

                if k == 0:
                    ce0_acc += float(ce_k.detach().item())
                    kl0_acc += float(kl_k.detach().item())
                    toks_processed += int(hp.shape[0])
                elif k == args.k_steps - 1:
                    kl3_acc += float(kl_k.detach().item())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_acc += float(total_loss.detach().item())
            n_batches += 1
            global_step += 1

            if n_batches % 25 == 0:
                torch.mps.empty_cache()

            if n_batches % 100 == 0 or n_batches == len(batches):
                torch.mps.empty_cache()
                dt = time.time() - ep_t0
                print(
                    f"  [Ep {epoch:2d}/{end_epoch} step {n_batches:3d}/{len(batches)}] "
                    f"lr_b={optimizer.param_groups[2]['lr']:.2e} loss={loss_acc/n_batches:.4f} "
                    f"kl0={kl0_acc/n_batches:.4f} ce0={ce0_acc/n_batches:.4f} "
                    f"kl3={kl3_acc/n_batches:.4f} ({toks_processed/max(dt,1e-6):,.0f} tok/s)",
                    flush=True,
                )

        torch.mps.empty_cache()
        ev_t0 = time.time()
        val_onpol = evaluate_split(
            model, val_onpol_seqs, H_flat, X_flat, V_flat, seq_starts, seq_lens,
            embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device,
            batch_size=args.batch_size, k_steps=args.k_steps,
        )
        val_tf = evaluate_split(
            model, val_tf_seqs, H_flat, X_flat, V_flat, seq_starts, seq_lens,
            embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device,
            batch_size=args.batch_size, k_steps=args.k_steps,
        )
        w4_health = check_eagle_w4_health_mps(model, device)
        ep_dt = time.time() - ep_t0

        print(
            f"\n=== EAGLE-1L Epoch {epoch:2d}/{end_epoch} ({ep_dt:.1f}s, eval {time.time()-ev_t0:.1f}s) ===",
            flush=True,
        )
        print(
            f"  val_onpol (n={val_onpol['n_pos']}, ||h|| p50={val_onpol['h_out_norm_p50']} p95={val_onpol['h_out_norm_p95']}): "
            f"k0={val_onpol['k0_top1']*100:.2f}%/{val_onpol['k0_top2']*100:.2f}% "
            f"k1={val_onpol['k1_top1']*100:.2f}%/{val_onpol['k1_top2']*100:.2f}% "
            f"k2={val_onpol['k2_top1']*100:.2f}%/{val_onpol['k2_top2']*100:.2f}% "
            f"k3={val_onpol['k3_top1']*100:.2f}%/{val_onpol['k3_top2']*100:.2f}% | "
            f"E_chain={val_onpol['e_chain_proxy']:.3f} score={val_onpol['score']:.5f}",
            flush=True,
        )
        print(
            f"  val_tf    (n={val_tf['n_pos']}): "
            f"k0={val_tf['k0_top1']*100:.2f}%/{val_tf['k0_top2']*100:.2f}% "
            f"k1={val_tf['k1_top1']*100:.2f}% k2={val_tf['k2_top1']*100:.2f}% k3={val_tf['k3_top1']*100:.2f}% | "
            f"W4_cos={w4_health['mean_w4_cos']:.5f} (min={w4_health['min_w4_cos']:.5f} {w4_health['min_w4_layer']}, kurt={w4_health['max_kurtosis']})\n",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_acc / max(n_batches, 1), 5),
            "train_kl0": round(kl0_acc / max(n_batches, 1), 5),
            "train_ce0": round(ce0_acc / max(n_batches, 1), 5),
            "train_kl3": round(kl3_acc / max(n_batches, 1), 5),
            "val_onpol": val_onpol,
            "val_tf": val_tf,
            "w4_health": w4_health,
            "epoch_sec": round(ep_dt, 2),
        }
        history.append(rec)

        if val_onpol["score"] > best_score:
            best_score = val_onpol["score"]
            best_epoch = epoch
            best_metrics = rec
            best_state = {
                k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()
            }
            # Save provisional checkpoint immediately
            k_sc, v_sc = calibrate_s8_kv_scales(
                model, train_onpol_seqs[:96] + train_tf_seqs[:32],
                H_flat, X_flat, V_flat, seq_starts, seq_lens, embed_w, device,
            )
            ckpt_payload = {
                "arch": "eagle_1layer_v1",
                "config": {
                    "hidden_size": 1536,
                    "inter_size": 4608,
                    "num_q_heads": 16,
                    "num_kv_heads": 2,
                    "head_dim": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 5000000.0,
                    "draft_vocab_size": 30720,
                    "warm_start_layer": 23,
                },
                "state_dict": best_state,
                "eagle_k_scales": k_sc,
                "eagle_v_scales": v_sc,
                "epoch": epoch,
                "metrics": rec,
                "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt_payload, str(args.out))
            print(
                f"  >>> NEW BEST EAGLE-1L checkpoint saved to {args.out} "
                f"(score={best_score:.5f}, k_scales={k_sc.tolist()}, v_scales={v_sc.tolist()}) <<<\n",
                flush=True,
            )

        args.log.write_text(
            json.dumps(
                {
                    "arch": "eagle_1layer_v1",
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "best_metrics": best_metrics,
                    "total_train_sec": round(time.time() - t_train0, 2),
                    "history": history,
                },
                indent=2,
            )
        )

    print(
        f"EAGLE-1L Training finished in {time.time() - t_train0:.1f}s! "
        f"Best epoch={best_epoch}, score={best_score:.5f}, ckpt={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
