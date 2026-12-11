"""Fast native MPS BF16 MiniCPM5-1B (LlamaForCausalLM) engine for extraction & oracle eval.

Exact architecture:
  24 layers, H=1536, I=4608, 16 Q heads, 2 KV heads, head_dim=128,
  rms_norm_eps=1e-6, rope_theta=5000000.0, vocab=130560, EOS={1, 130073}.

Always exposes PRE-FINAL-NORM hidden state `h` (Layer 23 output before `model.norm`),
so `logits = lm_head(rms_norm(h, model.norm.weight))`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("MINICPM5_MODEL_DIR", "model/minicpm5-1b"))
SAFETENSORS_PATH = MODEL_DIR / "model-00000-of-00001.safetensors"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
EOS_IDS = {1, 130073}


def format_chat_prompt(user_text: str) -> str:
    return (
        f"<s><|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def format_two_turn_prefix(turn1_user: str, turn1_assistant: str, turn2_user: str) -> str:
    return (
        f"<s><|im_start|>user\n{turn1_user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{turn1_assistant}<|im_end|>\n"
        f"<|im_start|>user\n{turn2_user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype) * weight.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [B, Hq, S, D], k: [B, Hkv, S, D], cos/sin: [B, 1, S, D] or [1, 1, S, D]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class FastMiniCPM5:
    def __init__(
        self,
        model_dir: str | Path = MODEL_DIR,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 8192,
    ):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_layers = 24
        self.hidden_size = 1536
        self.inter_size = 4608
        self.num_q_heads = 16
        self.num_kv_heads = 2
        self.head_dim = 128
        self.kv_groups = self.num_q_heads // self.num_kv_heads  # 8
        self.eps = 1e-6
        self.rope_theta = 5000000.0
        self.vocab_size = 130560

        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        st_path = self.model_dir / "model-00000-of-00001.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k).to(device=self.device, dtype=self.dtype)

        self.embed_weight = tensors["model.embed_tokens.weight"]  # [V, H]
        self.final_norm_weight = tensors["model.norm.weight"]  # [H]
        self.lm_head_weight = tensors["lm_head.weight"]  # [V, H]

        self.layers = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            self.layers.append(
                {
                    "in_norm": tensors[f"{p}.input_layernorm.weight"],
                    "q": tensors[f"{p}.self_attn.q_proj.weight"],
                    "k": tensors[f"{p}.self_attn.k_proj.weight"],
                    "v": tensors[f"{p}.self_attn.v_proj.weight"],
                    "o": tensors[f"{p}.self_attn.o_proj.weight"],
                    "post_norm": tensors[f"{p}.post_attention_layernorm.weight"],
                    "gate": tensors[f"{p}.mlp.gate_proj.weight"],
                    "up": tensors[f"{p}.mlp.up_proj.weight"],
                    "down": tensors[f"{p}.mlp.down_proj.weight"],
                }
            )

        # Precompute RoPE cache in FP32 then cast to dtype
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [max_seq, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq, D]
        self.cos_cache = emb.cos().to(device=self.device, dtype=self.dtype)
        self.sin_cache = emb.sin().to(device=self.device, dtype=self.dtype)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @torch.inference_mode()
    def hidden_to_logits(self, h: torch.Tensor) -> torch.Tensor:
        u = rms_norm(h, self.final_norm_weight, self.eps)
        return F.linear(u, self.lm_head_weight)

    @torch.inference_mode()
    def forward_full(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full sequence forward returning PRE-FINAL-NORM hidden states [B, S, H]."""
        B, S = input_ids.shape
        x = F.embedding(input_ids, self.embed_weight)
        if position_ids is None:
            cos = self.cos_cache[:S].view(1, 1, S, self.head_dim)
            sin = self.sin_cache[:S].view(1, 1, S, self.head_dim)
        else:
            cos = self.cos_cache[position_ids].unsqueeze(1)  # [B, 1, S, D]
            sin = self.sin_cache[position_ids].unsqueeze(1)

        if attn_mask is None:
            # IMPORTANT: PyTorch 2.12.1 MPS SDPA has a severe bug with is_causal=True!
            # Always pass an explicit boolean lower-triangular causal mask instead.
            attn_mask = torch.tril(
                torch.ones((1, 1, S, S), dtype=torch.bool, device=self.device)
            )
        for layer in self.layers:
            xn = rms_norm(x, layer["in_norm"], self.eps)
            q = F.linear(xn, layer["q"]).view(B, S, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = F.linear(xn, layer["k"]).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = F.linear(xn, layer["v"]).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            k_rep = k.repeat_interleave(self.kv_groups, dim=1)
            v_rep = v.repeat_interleave(self.kv_groups, dim=1)
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_q_heads * self.head_dim)
            x = x + F.linear(attn_out, layer["o"])

            xn2 = rms_norm(x, layer["post_norm"], self.eps)
            mlp_out = F.linear(
                F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                layer["down"],
            )
            x = x + mlp_out
        return x

    @torch.inference_mode()
    def generate_greedy_batch(
        self,
        prompt_id_lists: list[list[int]],
        max_new_tokens: int = 128,
        pad_id: int = 1,
    ) -> list[list[int]]:
        """Left-padded batched greedy generation with pre-allocated KV cache on MPS.

        Returns list of FULL token sequences (prompt + generated, up to and including EOS if hit).
        """
        B = len(prompt_id_lists)
        lens = [len(p) for p in prompt_id_lists]
        max_p = max(lens)
        max_total = max_p + max_new_tokens + 1

        # Build left-padded input_ids and real position_ids
        input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=self.device)
        pos_ids = torch.zeros((B, max_p), dtype=torch.long, device=self.device)
        valid_mask = torch.zeros((B, max_total), dtype=torch.bool, device=self.device)
        for i, p in enumerate(prompt_id_lists):
            pad_len = max_p - len(p)
            input_ids[i, pad_len:] = torch.tensor(p, dtype=torch.long, device=self.device)
            pos_ids[i, pad_len:] = torch.arange(len(p), dtype=torch.long, device=self.device)
            valid_mask[i, pad_len:max_p] = True

        # Pre-allocate KV caches: [L, B, Hkv, max_total, D]
        k_caches = [
            torch.empty((B, self.num_kv_heads, max_total, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        v_caches = [
            torch.empty((B, self.num_kv_heads, max_total, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

        # Prefill mask: [B, 1, max_p, max_p]
        causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=self.device))
        prefill_mask = causal.view(1, 1, max_p, max_p) & valid_mask[:, :max_p].view(B, 1, 1, max_p)
        # Ensure padded query rows attend to at least themselves to avoid NaN softmax
        diag = torch.eye(max_p, dtype=torch.bool, device=self.device).view(1, 1, max_p, max_p)
        prefill_mask = prefill_mask | diag

        x = F.embedding(input_ids, self.embed_weight)
        cos = self.cos_cache[pos_ids].unsqueeze(1)
        sin = self.sin_cache[pos_ids].unsqueeze(1)

        for li, layer in enumerate(self.layers):
            xn = rms_norm(x, layer["in_norm"], self.eps)
            q = F.linear(xn, layer["q"]).view(B, max_p, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = F.linear(xn, layer["k"]).view(B, max_p, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = F.linear(xn, layer["v"]).view(B, max_p, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            k_caches[li][:, :, :max_p, :] = k
            v_caches[li][:, :, :max_p, :] = v
            k_rep = k.repeat_interleave(self.kv_groups, dim=1)
            v_rep = v.repeat_interleave(self.kv_groups, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=prefill_mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, max_p, self.num_q_heads * self.head_dim)
            x = x + F.linear(attn_out, layer["o"])

            xn2 = rms_norm(x, layer["post_norm"], self.eps)
            x = x + F.linear(
                F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                layer["down"],
            )

        next_logits = self.hidden_to_logits(x[:, -1, :])  # [B, V]
        next_tok = next_logits.argmax(dim=-1)  # [B]

        generated = [[] for _ in range(B)]
        finished = [False] * B
        cur_pos = torch.tensor(lens, dtype=torch.long, device=self.device)  # next token position
        cache_len = max_p

        for step in range(max_new_tokens):
            tok_cpu = next_tok.tolist()
            all_done = True
            for i in range(B):
                if not finished[i]:
                    generated[i].append(tok_cpu[i])
                    if tok_cpu[i] in EOS_IDS:
                        finished[i] = True
                    else:
                        all_done = False
            if all_done or step == max_new_tokens - 1:
                break

            valid_mask[:, cache_len] = True
            step_mask = valid_mask[:, : cache_len + 1].view(B, 1, 1, cache_len + 1)

            x = F.embedding(next_tok.unsqueeze(1), self.embed_weight)  # [B, 1, H]
            cos = self.cos_cache[cur_pos].view(B, 1, 1, self.head_dim)
            sin = self.sin_cache[cur_pos].view(B, 1, 1, self.head_dim)

            for li, layer in enumerate(self.layers):
                xn = rms_norm(x, layer["in_norm"], self.eps)
                q = F.linear(xn, layer["q"]).view(B, 1, self.num_q_heads, self.head_dim).transpose(1, 2)
                k = F.linear(xn, layer["k"]).view(B, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = F.linear(xn, layer["v"]).view(B, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                k_caches[li][:, :, cache_len : cache_len + 1, :] = k
                v_caches[li][:, :, cache_len : cache_len + 1, :] = v
                k_slice = k_caches[li][:, :, : cache_len + 1, :].repeat_interleave(self.kv_groups, dim=1)
                v_slice = v_caches[li][:, :, : cache_len + 1, :].repeat_interleave(self.kv_groups, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k_slice, v_slice, attn_mask=step_mask)
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, self.num_q_heads * self.head_dim)
                x = x + F.linear(attn_out, layer["o"])

                xn2 = rms_norm(x, layer["post_norm"], self.eps)
                x = x + F.linear(
                    F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                    layer["down"],
                )

            next_logits = self.hidden_to_logits(x[:, 0, :])
            next_tok = next_logits.argmax(dim=-1)
            cur_pos += 1
            cache_len += 1

        return [p + g for p, g in zip(prompt_id_lists, generated)]

    @torch.inference_mode()
    def greedy_rollout_single_with_hidden(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
    ) -> tuple[list[int], torch.Tensor, list[int]]:
        """Single-sequence greedy rollout returning:
        - full_ids: prompt_ids + generated_ids
        - hidden_states: PRE-FINAL-NORM hidden states [len(full_ids), H] (CPU FP16)
        - greedy_next: argmax token at every position [len(full_ids)]
        """
        full_ids = self.generate_greedy_batch([prompt_ids], max_new_tokens=max_new_tokens)[0]
        inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        h = self.forward_full(inp)[0]  # [S, H]
        logits = self.hidden_to_logits(h)  # [S, V]
        g = logits.argmax(dim=-1).cpu().tolist()
        return full_ids, h.to(torch.float16).cpu(), g
