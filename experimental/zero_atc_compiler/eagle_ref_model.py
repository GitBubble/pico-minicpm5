#!/usr/bin/env python3
"""100% SS928V100 NPU-Native 1-Layer EAGLE-3 Transformer Drafter (`Eagle1LayerDrafter`, 33.04M params).

Maps 1:1 to silicon-proven `DONOR_N24_OM` Layer 23 (`verify_b8_paged16k_s8.om`):
  1. Scale-Invariant Dual Linear Fusion (`fc_h`, `fc_e`, 4.72M params):
       h_n = unit_rmsnorm(h)                            # ||h_n|| == sqrt(1536) == 39.19 ALWAYS!
       e_n = unit_rmsnorm(e)                            # ||e_n|| == sqrt(1536) == 39.19 ALWAYS!
       x   = fc_h(h_n * norm_h.weight) + fc_e(e_n * norm_e.weight)
  2. Exact MiniCPM5 1-Layer GQA(16/2, head_dim=128, rope_theta=5e6) Transformer Block (28.32M params):
       u1    = input_layernorm(x)
       q,k,v = q_proj(u1), k_proj(u1), v_proj(u1)       # 2048, 256, 256 (bias=False)
       q,k   = apply_rope(q, k, pos)
       attn  = causal_gqa_sdpa(q, k, v, kv_cache)
       h_m   = x + o_proj(attn)
       u2    = post_attention_layernorm(h_m)
       h_out = h_m + down_proj(silu(gate_proj(u2)) * up_proj(u2))
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from eagle_train.medusa_model import RMSNorm, unit_rmsnorm
except ImportError:
    from ..eagle_train.medusa_model import RMSNorm, unit_rmsnorm  # type: ignore[no-redef]


def _build_rope_cos_sin(pos: torch.Tensor, head_dim: int = 128, theta: float = 5000000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos.float().reshape(-1), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [N, 128]
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D] or [B, 1, T, D]
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    while cos.ndim < xf.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return (xf * cos + rot * sin).to(x.dtype)


class Eagle1LayerDrafter(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1536,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        intermediate_size: int = 4608,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5000000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.inter_size = intermediate_size
        self.eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.kv_groups = num_attention_heads // num_key_value_heads

        # 1. Scale-Invariant Dual Linear Fusion
        self.norm_h = RMSNorm(hidden_size, rms_norm_eps)
        self.norm_e = RMSNorm(hidden_size, rms_norm_eps)
        self.fc_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_e = nn.Linear(hidden_size, hidden_size, bias=False)

        # 2. Exact MiniCPM5 1-Layer Transformer Block (GQA 16/2, head_dim=128)
        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass supporting both prefill/sequence `[B, T, 1536]` and cached step/tree inference."""
        B, T, _ = h.shape
        x = self.fc_h(self.norm_h(h)) + self.fc_e(self.norm_e(e))

        u1 = self.input_layernorm(x)
        q = self.q_proj(u1).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(u1).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(u1).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = _build_rope_cos_sin(pos_ids, self.head_dim, self.rope_theta)
        cos = cos.view(B, 1, T, self.head_dim) if pos_ids.ndim == 2 else cos.view(1, 1, T, self.head_dim)
        sin = sin.view(B, 1, T, self.head_dim) if pos_ids.ndim == 2 else sin.view(1, 1, T, self.head_dim)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_full = torch.cat([kv_cache[0], k], dim=2)
            v_full = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_full, v_full = k, v

        k_rep = k_full.repeat_interleave(self.kv_groups, dim=1)
        v_rep = v_full.repeat_interleave(self.kv_groups, dim=1)

        scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if attn_mask is not None:
            scores = scores + attn_mask.float()
        elif kv_cache is None and T > 1:
            causal = torch.triu(torch.full((T, T), -1e9, device=h.device, dtype=torch.float32), diagonal=1)
            scores = scores + causal
        probs = F.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v_rep.float()).to(x.dtype)
        attn = attn.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)

        h_m = x + self.o_proj(attn)
        u2 = self.post_attention_layernorm(h_m)
        h_out = h_m + self.down_proj(F.silu(self.gate_proj(u2)) * self.up_proj(u2))
        return h_out, (k_full, v_full)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_eagle_checkpoint(ckpt_path) -> Tuple[Eagle1LayerDrafter, dict]:
    """Load a trained `Eagle1LayerDrafter` checkpoint cleanly (handling flexible key naming)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    # Map alternate config keys from M5 Max training (`num_q_heads`, `inter_size`)
    if "num_q_heads" in cfg and "num_attention_heads" not in cfg:
        cfg["num_attention_heads"] = cfg["num_q_heads"]
    if "inter_size" in cfg and "intermediate_size" not in cfg:
        cfg["intermediate_size"] = cfg["inter_size"]
    valid_keys = {
        "hidden_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "intermediate_size", "rms_norm_eps", "rope_theta",
    }
    init_cfg = {k: v for k, v in cfg.items() if k in valid_keys}
    model = Eagle1LayerDrafter(**init_cfg).float().eval()
    norm_aliases = {
        "norm_h": "norm_h.weight",
        "norm_e": "norm_e.weight",
        "input_layernorm": "input_layernorm.weight",
        "post_attention_layernorm": "post_attention_layernorm.weight",
    }
    sd = {norm_aliases.get(k, k): v.float() for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model, ckpt
