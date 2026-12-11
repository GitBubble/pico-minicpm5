#!/usr/bin/env python3
"""100% SS928V100 NPU-Native 1-Layer EAGLE-3 Drafter (Eagle1LayerDrafter).

Maps 1:1 to our silicon-proven MiniCPM5-1B DONOR_N1_OM (Zero custom ops, Zero ATC!):
  - Scale-Invariant Dual Linear Fusion (4.72M params):
      h_n = unit_rmsnorm(h) * norm_h        # ||unit_rmsnorm(h)|| == sqrt(1536) == 39.19 ALWAYS
      e_n = unit_rmsnorm(e) * norm_e
      x   = fc_h(h_n) + fc_e(e_n)
  - Exact MiniCPM5-1B 1-Layer GQA(16/2, head_dim=128) Transformer Block (28.31M params):
      u1    = input_layernorm(x)            # RMSNorm(1536, eps=1e-6)
      q,k,v = q_proj(u1)[2048], k_proj(u1)[256], v_proj(u1)[256]
      q,k   = apply_rope(q, k, pos_ids)     # exact MiniCPM5 RoPE (theta=5,000,000)
      attn  = GQA_sdpa(q, k, v)
      h_m   = x + o_proj(attn)              # standard +1.0 residual (matches LlamaForCausalLM / DONOR_N1_OM)
      u2    = post_attention_layernorm(h_m)
      h_out = h_m + down_proj(SiLU(gate_proj(u2)) * up_proj(u2))  # 1536 -> 4608 -> 1536
Total: 33,036,288 params (~16.5 MiB W4-PLUT, 1:1 with MiniCPM5 Layer 23 & DONOR_N1_OM).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def unit_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_w(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return unit_rmsnorm(x, eps) * weight.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [B, Hq, S, D], k: [B, Hkv, S, D], cos/sin: [..., 1, S, D]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def fake_quant_s8_per_head(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact SS928V100 per-head symmetric S8 KV quantization: x: [B, Hkv, S, D], scales: [Hkv]."""
    sc = scales.to(device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
    q = torch.clamp(torch.round(x.float() / sc), -127.0, 127.0)
    return (q * sc).to(x.dtype)


def build_ttt_attn_mask(seq_len: int, step_k: int, device: torch.device) -> torch.Tensor:
    """Build exact boolean attention mask [1, 1, S, (k+1)*S] for EAGLE-3 TTT step `step_k`.

    Keys are concatenated [K^(0), K^(1), ..., K^(k)] of total length (k+1)*S.
    Query index `i` (0 <= i < S) represents draft step `k` from anchor `p = i - k`:
      - Block m = 0 (real/step-0 KV): attends to j <= i - k
      - Block m in 1..k (draft step m KV): attends to j == i - (k - m)
    Note: block m = k ALWAYS sets j == i (self-attention), so no row is ever all-False.
    """
    S = seq_len
    rows = torch.arange(S, device=device).unsqueeze(1)  # [S, 1]
    cols = torch.arange(S, device=device).unsqueeze(0)  # [1, S]
    blocks = []
    # Block m = 0: j <= i - k
    blocks.append(cols <= (rows - step_k))
    # Blocks m = 1..k: j == i - (k - m)
    for m in range(1, step_k + 1):
        blocks.append(cols == (rows - (step_k - m)))
    mask = torch.cat(blocks, dim=1)  # [S, (k+1)*S]
    return mask.view(1, 1, S, (step_k + 1) * S)


class Eagle1LayerDrafter(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1536,
        inter_size: int = 4608,
        num_q_heads: int = 16,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5000000.0,
        max_seq_len: int = 8192,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_groups = num_q_heads // num_kv_heads
        self.eps = rms_norm_eps
        self.rope_theta = rope_theta

        # 1. Scale-Invariant Dual Linear Fusion (4.72M params)
        self.norm_h = nn.Parameter(torch.ones(hidden_size))
        self.norm_e = nn.Parameter(torch.ones(hidden_size))
        self.fc_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_e = nn.Linear(hidden_size, hidden_size, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 2. Exact MiniCPM5-1B 1-Layer GQA(16/2, head_dim=128) Transformer Block (28.31M params)
        self.input_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)

        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

        # Precompute RoPE buffers (non-persistent so state_dict stays pure weights)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)

        self._init_fusion_weights()

    def _init_fusion_weights(self):
        # Smooth, low-kurtosis Gaussian init (kurtosis ~ 3.0 -> W4-PLUT cos >= 0.992 from step 0!)
        nn.init.normal_(self.fc_h.weight, mean=0.0, std=0.025)
        nn.init.normal_(self.fc_e.weight, mean=0.0, std=0.025)
        nn.init.ones_(self.norm_h)
        nn.init.ones_(self.norm_e)

    def warm_start_from_minicpm5(self, model_dir: str | Path, layer_idx: int = 23):
        """Warm-start the 1-Layer Transformer block directly from MiniCPM5-1B Layer `layer_idx`."""
        st_path = Path(model_dir) / "model-00000-of-00001.safetensors"
        p = f"model.layers.{layer_idx}"
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            with torch.no_grad():
                self.input_layernorm.copy_(f.get_tensor(f"{p}.input_layernorm.weight").float())
                self.q_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.q_proj.weight").float())
                self.k_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.k_proj.weight").float())
                self.v_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.v_proj.weight").float())
                self.o_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.o_proj.weight").float())
                self.post_attention_layernorm.copy_(
                    f.get_tensor(f"{p}.post_attention_layernorm.weight").float()
                )
                self.gate_proj.weight.copy_(f.get_tensor(f"{p}.mlp.gate_proj.weight").float())
                self.up_proj.weight.copy_(f.get_tensor(f"{p}.mlp.up_proj.weight").float())
                self.down_proj.weight.copy_(f.get_tensor(f"{p}.mlp.down_proj.weight").float())

    def fuse(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h_n = unit_rmsnorm(h, self.eps) * self.norm_h.to(h.dtype)
        e_n = unit_rmsnorm(e, self.eps) * self.norm_e.to(e.dtype)
        return self.fc_h(self.drop(h_n)) + self.fc_e(self.drop(e_n))

    def _mlp_block(self, h_m: torch.Tensor) -> torch.Tensor:
        u2 = rms_norm_w(h_m, self.post_attention_layernorm, self.eps)
        mlp = self.down_proj(self.drop(F.silu(self.gate_proj(u2)) * self.up_proj(u2)))
        return h_m + mlp

    def _get_rope(self, pos_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [S] or [B, S]
        cos = self.cos_cache[pos_ids].to(dtype)
        sin = self.sin_cache[pos_ids].to(dtype)
        if pos_ids.ndim == 1:
            cos = cos.view(1, 1, pos_ids.shape[0], self.head_dim)
            sin = sin.view(1, 1, pos_ids.shape[0], self.head_dim)
        else:
            cos = cos.unsqueeze(1)  # [B, 1, S, D]
            sin = sin.unsqueeze(1)
        return cos, sin

    def forward_ttt(
        self,
        h_seq: torch.Tensor,
        e_seq: torch.Tensor,
        k_steps: int = 4,
        masks_cache: Optional[list[torch.Tensor]] = None,
    ) -> list[torch.Tensor]:
        """Parallel EAGLE-3 Training-Time Test (TTT) forward over K unrolled draft steps.

        Args:
          h_seq: [B, S, H] real MiniCPM5 hidden states h_0 .. h_{S-1}
          e_seq: [B, S, H] shifted token embeddings emb(x_1) .. emb(x_S)
          k_steps: number of unrolled steps (default 4: k = 0, 1, 2, 3)

        Returns:
          outputs: list of length `k_steps`, each [B, S, H]:
            outputs[k][:, i, :] = h_hat^{(k+1)}_{i+1} produced at draft step `k`
            from anchor `p = i - k`, predicting token `x_{i+2}` (target hidden `h_{i+1}`).
        """
        B, S, _ = h_seq.shape
        device = h_seq.device
        dtype = h_seq.dtype
        pos_ids = torch.arange(S, device=device, dtype=torch.long)
        cos_f, sin_f = self._get_rope(pos_ids, torch.float32)

        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []

        h_cur = h_seq
        for step_k in range(k_steps):
            x = self.fuse(h_cur, e_seq)
            u1 = rms_norm_w(x, self.input_layernorm, self.eps)
            q = self.q_proj(u1).view(B, S, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(u1).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(u1).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos_f.to(q.dtype), sin_f.to(q.dtype))

            k_list.append(k)
            v_list.append(v)

            k_cat = torch.cat(k_list, dim=2) if step_k > 0 else k
            v_cat = torch.cat(v_list, dim=2) if step_k > 0 else v
            k_rep = k_cat.repeat_interleave(self.kv_groups, dim=1)
            v_rep = v_cat.repeat_interleave(self.kv_groups, dim=1)

            if masks_cache is not None and step_k < len(masks_cache):
                attn_mask = masks_cache[step_k]
            else:
                attn_mask = build_ttt_attn_mask(S, step_k, device)

            # NEVER use is_causal=True on MPS PyTorch 2.12.1! Always explicit boolean attn_mask.
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_q_heads * self.head_dim)
            h_m = x + self.o_proj(self.drop(attn_out))
            h_out = self._mlp_block(h_m)
            outputs.append(h_out)

            if step_k + 1 < k_steps:
                # Shift right by 1 so index `i` receives O^(step_k)[i - 1] = h_hat^(step_k+1)_i
                pad_zero = torch.zeros((B, 1, self.hidden_size), device=device, dtype=h_out.dtype)
                h_cur = torch.cat([pad_zero, h_out[:, :-1, :]], dim=1)

        return outputs

    @torch.inference_mode()
    def forward_kv(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        pos_ids: torch.Tensor,
        k_cache: Optional[torch.Tensor] = None,
        v_cache: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        k_scales: Optional[torch.Tensor] = None,
        v_scales: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact sequential / tree-step forward with real EAGLE KV cache.

        Args:
          h: [B, S_new, H]
          e: [B, S_new, H]
          pos_ids: [S_new] or [B, S_new]
          k_cache, v_cache: optional [B, Hkv, S_past, D] (already S8-quantized if simulating S8 KV!)
          attn_mask: optional boolean [B or 1, 1, S_new, S_past + S_new]; if None, causal over new tokens.
          k_scales, v_scales: optional [Hkv] per-head S8 KV quantization scales.

        Returns:
          h_out: [B, S_new, H]
          k_new: [B, Hkv, S_new, D] (quantized if k_scales is set)
          v_new: [B, Hkv, S_new, D] (quantized if v_scales is set)
        """
        B, S_new, _ = h.shape
        device = h.device
        dtype = h.dtype
        cos, sin = self._get_rope(pos_ids, dtype)

        x = self.fuse(h, e)
        u1 = rms_norm_w(x, self.input_layernorm, self.eps)
        q = self.q_proj(u1).view(B, S_new, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(u1).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(u1).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k_new = apply_rope(q, k_new, cos, sin)

        if k_scales is not None:
            k_new = fake_quant_s8_per_head(k_new, k_scales)
        if v_scales is not None:
            v_new = fake_quant_s8_per_head(v_new, v_scales)

        if k_cache is not None and k_cache.shape[2] > 0:
            S_past = k_cache.shape[2]
            k_all = torch.cat([k_cache, k_new], dim=2)
            v_all = torch.cat([v_cache, v_new], dim=2)
        else:
            S_past = 0
            k_all = k_new
            v_all = v_new

        if attn_mask is None:
            past_ok = torch.ones((S_new, S_past), dtype=torch.bool, device=device)
            new_causal = torch.tril(torch.ones((S_new, S_new), dtype=torch.bool, device=device))
            attn_mask = torch.cat([past_ok, new_causal], dim=1).view(1, 1, S_new, S_past + S_new)

        k_rep = k_all.repeat_interleave(self.kv_groups, dim=1)
        v_rep = v_all.repeat_interleave(self.kv_groups, dim=1)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S_new, self.num_q_heads * self.head_dim)
        h_m = x + self.o_proj(attn_out)
        h_out = self._mlp_block(h_m)
        return h_out, k_new, v_new


def run_ttt_equivalence_unit_test():
    """MANDATORY Gate-0 Unit Test: Assert parallel K=4 TTT matches sequential KV rollout < 1e-4!"""
    torch.manual_seed(12345)
    T = 16
    S = T - 1  # 15 pairs (h_0..h_14, e_1..e_15)
    K = 4

    for dev_name in ("cpu", "mps"):
        if dev_name == "mps" and not torch.backends.mps.is_available():
            continue
        device = torch.device(dev_name)
        model = Eagle1LayerDrafter(dropout=0.0).to(device=device, dtype=torch.float32)
        model.eval()

        # Realistic hidden state magnitudes (||h|| ~ 100, ||e|| ~ 1.1)
        h_seq = torch.randn(1, S, 1536, device=device) * 3.0
        e_seq = torch.randn(1, S, 1536, device=device) * 0.03

        with torch.no_grad():
            par_outs = model.forward_ttt(h_seq, e_seq, k_steps=K)  # list of 4 x [1, S, 1536]

        # Now run EXACT token-by-token sequential KV-cache rollout from EVERY anchor p = 0 .. S-K
        max_diffs = [0.0] * K
        for p in range(0, S - K + 1):
            # 1. Populate real prefix KV cache for positions 0 .. p-1
            if p > 0:
                pos_pref = torch.arange(p, device=device, dtype=torch.long)
                _, k_pref, v_pref = model.forward_kv(
                    h_seq[:, :p, :], e_seq[:, :p, :], pos_pref
                )
            else:
                k_pref, v_pref = None, None

            # 2. Draft K=4 sequential steps starting from anchor p
            k_cur, v_cur = k_pref, v_pref
            h_in = h_seq[:, p : p + 1, :]
            for step_k in range(K):
                pos_i = p + step_k
                e_in = e_seq[:, pos_i : pos_i + 1, :]
                pos_t = torch.tensor([pos_i], device=device, dtype=torch.long)
                h_out, k_new, v_new = model.forward_kv(h_in, e_in, pos_t, k_cur, v_cur)
                k_cur = k_new if k_cur is None else torch.cat([k_cur, k_new], dim=2)
                v_cur = v_new if v_cur is None else torch.cat([v_cur, v_new], dim=2)

                diff = (h_out[0, 0] - par_outs[step_k][0, pos_i]).abs().max().item()
                if diff > max_diffs[step_k]:
                    max_diffs[step_k] = diff
                h_in = h_out

        print(
            f"[UNIT TEST {dev_name.upper()}] Parallel K={K} TTT vs Sequential KV-cache max_abs_diff: "
            + ", ".join(f"k={k}: {d:.2e}" for k, d in enumerate(max_diffs)),
            flush=True,
        )
        for k, d in enumerate(max_diffs):
            assert d < 1e-4, f"TTT equivalence FAILED on {dev_name} step k={k}: diff={d}"

        # Also test backward pass on device
        model.train()
        outs_train = model.forward_ttt(h_seq, e_seq, k_steps=K)
        loss = sum(o.pow(2).mean() for o in outs_train)
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in model.parameters()
        )
        assert grad_ok, f"Non-finite or missing gradient on {dev_name}!"
        print(f"[UNIT TEST {dev_name.upper()}] Backward pass finite gradient check: PASS", flush=True)

    # Verify Layer-23 warm-start (when MiniCPM5 safetensors is present) & param count
    import os

    m_ws = Eagle1LayerDrafter()
    model_dir = Path(os.environ.get("MINICPM5_MODEL_DIR", "model/minicpm5-1b"))
    if (model_dir / "model-00000-of-00001.safetensors").exists():
        m_ws.warm_start_from_minicpm5(model_dir, layer_idx=23)
    n_params = sum(p.numel() for p in m_ws.parameters())
    print(f"[UNIT TEST] Eagle1LayerDrafter total params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)
    assert n_params == 33036288, f"Unexpected param count: {n_params}"
    print("[UNIT TEST] ALL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    run_ttt_equivalence_unit_test()
