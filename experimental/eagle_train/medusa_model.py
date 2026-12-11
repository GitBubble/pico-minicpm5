#!/usr/bin/env python3
"""100% SS928V100 NPU-Native Token-Conditioned Cascaded Medusa-5 Drafter.

Every single operation maps 1:1 to silicon-proven `DONOR_N1_OM` (`layer0_ctx256.om`) nodes
(`N000 Cast`, `N038 Add`, `N039 RMSNorm`, `N040 Quant`, `N041 gate`, `N042 SiLU`, `N043 up`,
`N044 Mul+Quant`, `N045 down`, `N046 Add+CastFP32`) — ZERO custom ops, ZERO ATC!

Architecture (84.9M params -> 84.9 MB W8 ~4.1 ms, or 42.5 MB W4-PLUT ~2.1 ms on SS928V100):
  1. Token Adapter:  z0  = h + SwiGLU_e(e)                  [1536 -> 4608 -> 1536]
  2. Head-1 Block:   h_1 = z0 + SwiGLU_1(z0)                [1536 -> 4608 -> 1536]
  3. Shared Trunk:   act = SiLU(gate_2(norm_2(h_1))) * up_2(norm_2(h_1))  [1536 -> 4608]
  4. Parallel Heads: h_k = h_1 + down_k(act), k in {2,3,4,5}              [4608 -> 1536]

Supports BOTH:
  - 1-Pass Medusa-5 Tree (all 5 heads in 1 forward + 1 `head_flat_b8_w4.om` = ~11 ms draft!)
  - 2-Pass Conditioned Hydra-Tree (Pass 1 predicts h_1 + Top-2 t1_a/t1_b; Pass 2 re-runs the
    EXACT SAME model on (h_1, emb(t1_a)) and (h_1, emb(t1_b)) -> ~22 ms draft!)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def unit_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit RMSNorm matching SS928V100 `N39` 1:1 (`||y||_2 == sqrt(D)`)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int = 1536, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unit_rmsnorm(x, self.eps) * self.weight.to(x.dtype)


class TokenConditionedMedusa5(nn.Module):
    def __init__(self, hidden_size: int = 1536, inter_size: int = 4608, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.eps = eps

        # Stage 1: Token Adapter SwiGLU(e)
        self.norm_e = RMSNorm(hidden_size, eps)
        self.gate_e = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_e = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_e = nn.Linear(inter_size, hidden_size, bias=False)

        # Stage 2: Head-1 Transition SwiGLU(z0)
        self.norm_1 = RMSNorm(hidden_size, eps)
        self.gate_1 = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_1 = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_1 = nn.Linear(inter_size, hidden_size, bias=False)

        # Stage 3: Shared Multi-Head Trunk SwiGLU(h_1) -> 4 parallel down projections
        self.norm_2 = RMSNorm(hidden_size, eps)
        self.gate_2 = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_2 = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_2 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_3 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_4 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_5 = nn.Linear(inter_size, hidden_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for lin in (self.gate_e, self.up_e, self.gate_1, self.up_1, self.gate_2, self.up_2):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        for lin in (self.down_e, self.down_1, self.down_2, self.down_3, self.down_4, self.down_5):
            nn.init.normal_(lin.weight, mean=0.0, std=0.002)

    def forward_step1(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """Compute only Head-1 hidden state h_1 (42.4M params)."""
        ue = self.norm_e(e)
        z0 = h + self.down_e(F.silu(self.gate_e(ue)) * self.up_e(ue))
        u1 = self.norm_1(z0)
        h1 = z0 + self.down_1(F.silu(self.gate_1(u1)) * self.up_1(u1))
        return h1

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Compute all 5 predicted pre-final-norm hidden states (h_1, h_2, h_3, h_4, h_5)."""
        h1 = self.forward_step1(h, e)
        u2 = self.norm_2(h1)
        act = F.silu(self.gate_2(u2)) * self.up_2(u2)
        h2 = h1 + self.down_2(act)
        h3 = h1 + self.down_3(act)
        h4 = h1 + self.down_4(act)
        h5 = h1 + self.down_5(act)
        return h1, h2, h3, h4, h5

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DualStreamMedusa5(nn.Module):
    """v2 100% SS928V100 NPU-Native Normalized Dual-Stream Medusa-5 (106.1M params).

    Fixes the v1 Layer-23 norm echo bug (`||h|| = 250-350 >> ||e|| = 1.1`):
      0. `h_n = unit_rmsnorm(h)`   (`||h_n|| == sqrt(1536) == 39.19` ALWAYS — Pass-1 & Pass-2 invariant!)
      1a. `z_h = h_n + SwiGLU_h(norm_h(h_n))`   (rotates `h_n` out of `a[0]` logit echo!)
      1b. `z_0 = z_h + SwiGLU_e(norm_e(e))`     (fuses token `e` at equal ~39.2 scale!)
      2.  `h_1 = z_0 + SwiGLU_1(norm_1(z_0))`
      3.  `act = SiLU(gate_2(norm_2(h_1))) * up_2(norm_2(h_1))`
          `h_k = h_1 + down_k(act)`, k in {2, 3, 4, 5}

    Maps 1:1 to `DONOR_N1_OM` (`N00, N38..N46`) — ~4.4 ms W4-PLUT (51.4 MiB) / ~7.7 ms W8 (102 MiB).
    """

    def __init__(self, hidden_size: int = 1536, inter_size: int = 4608, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.eps = eps

        # Stage 1a: Context Stream SwiGLU_h(unit_rmsnorm(h))
        self.norm_h = RMSNorm(hidden_size, eps)
        self.gate_h = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_h = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_h = nn.Linear(inter_size, hidden_size, bias=False)

        # Stage 1b: Token Stream SwiGLU_e(e)
        self.norm_e = RMSNorm(hidden_size, eps)
        self.gate_e = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_e = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_e = nn.Linear(inter_size, hidden_size, bias=False)

        # Stage 2: Head-1 Transition SwiGLU_1(z0)
        self.norm_1 = RMSNorm(hidden_size, eps)
        self.gate_1 = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_1 = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_1 = nn.Linear(inter_size, hidden_size, bias=False)

        # Stage 3: Shared Multi-Head Trunk SwiGLU_2(h1) -> down_2..down_5
        self.norm_2 = RMSNorm(hidden_size, eps)
        self.gate_2 = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_2 = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_2 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_3 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_4 = nn.Linear(inter_size, hidden_size, bias=False)
        self.down_5 = nn.Linear(inter_size, hidden_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for lin in (
            self.gate_h, self.up_h,
            self.gate_e, self.up_e,
            self.gate_1, self.up_1,
            self.gate_2, self.up_2,
        ):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        for lin in (
            self.down_h, self.down_e, self.down_1,
            self.down_2, self.down_3, self.down_4, self.down_5,
        ):
            nn.init.normal_(lin.weight, mean=0.0, std=0.002)

    def forward_step1(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h_n = unit_rmsnorm(h, self.eps)
        uh = self.norm_h(h_n)
        z_h = h_n + self.down_h(F.silu(self.gate_h(uh)) * self.up_h(uh))
        ue = self.norm_e(e)
        z_0 = z_h + self.down_e(F.silu(self.gate_e(ue)) * self.up_e(ue))
        u1 = self.norm_1(z_0)
        h_1 = z_0 + self.down_1(F.silu(self.gate_1(u1)) * self.up_1(u1))
        return h_1

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h1 = self.forward_step1(h, e)
        u2 = self.norm_2(h1)
        act = F.silu(self.gate_2(u2)) * self.up_2(u2)
        h2 = h1 + self.down_2(act)
        h3 = h1 + self.down_3(act)
        h4 = h1 + self.down_4(act)
        h5 = h1 + self.down_5(act)
        return h1, h2, h3, h4, h5

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_medusa_checkpoint(ckpt_path) -> tuple[nn.Module, str, dict]:
    """Load either v1 (`TokenConditionedMedusa5`) or v2 (`DualStreamMedusa5`) checkpoint cleanly."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["state_dict"]
    arch = ckpt.get("arch")
    if arch is None:
        arch = "dual_stream_v2" if "gate_h.weight" in sd else "v1"
    cfg = ckpt.get("config", {"hidden_size": 1536, "inter_size": 4608, "eps": 1e-6})
    cls = DualStreamMedusa5 if arch == "dual_stream_v2" else TokenConditionedMedusa5
    model = cls(**cfg).float().eval()
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return model, arch, ckpt
