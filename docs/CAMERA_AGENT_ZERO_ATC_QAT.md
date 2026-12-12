# Camera-Agent (`LiteLM-M`) Zero-ATC 1K–16K PagedAttention + Hardware-Exact QAT

[中文](CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md)

This document records the Zero-ATC binary repacking, DPICO hardware clamp audit, and zero-leakage hardware-exact QAT workflow that brought the fine-tuned camera-agent model (`LiteLM-M`, fine-tuned from `openbmb/MiniCPM5-1B`) to **`364 / 365` (`99.73%`) forced top-1 agreement**, **`10 / 11` independent greedy free-gen exact parity** (`11/11` exact tool names), **`min_cos = 0.99351 / mean_cos = 0.99833`** across all 130,560 logits, **`3.89 s` cold B32 prefill** (`19.1x` faster than legacy ATC `74.5 s`), **`474.1 ms` warm 810-token prefix TTFT** (`157x` faster), and **`15.14–18.12 tok/s`** Native-S8 decode with **`+0.000 MB` MMZ leak** on **Euler Pi 2.0 (Hi3403 / SS928V100, `SS928V100_SDK_V2.0.2.2`)**.

> **Scope & Safety Note**: All numbers below labeled `[REAL-board]` were measured directly on reference hardware (`Euler Pi 2.0`, `SS928V100_SDK_V2.0.2.2`) against the frozen 11-case benchmark (`cpu_short_prompt_golden.json`, 365 tokens including EOS, 810-token shared camera system prefix). `camera_dispatch_allowed` remains `false`; this release proves model fidelity and runtime efficiency, not downstream actuation authorization. No SDK libraries or raw FP32 checkpoint weights are included.

---

## 1. Root Causes Fixed (Zero ATC Calls, Zero MMZ/Latency Overhead)

1. **Exhaustive 121-Node DPICO Hardware Clamp Audit (`repack_litelm_m.py`)**:
   - Auditing every node in `decode.om`, `prefill.om`, and `head_flat.om` uncovered legacy clamps baked into stock MiniCPM5 donor OMs that severely clipped `LiteLM-M` activations:
     - `add_mid +0xF8` clamped `L01..L15` FP16 residual sums at `±10..±75` while `LiteLM-M` reached `28..84` -> widened to full IEEE-754 FP16 `±65504.0` (`L00` S16 `±16384.0`).
     - All 70 FP16 Cube projections widened to `±65504.0`; all 98 S16 Cube projections, 144 S16 vector quantizers, and head `N03 +0xC8` widened from legacy 12-bit `±2048` to 16-bit `±16384.0`.
     - `rope_q +0x158` and `pv +0x158` widened to `±4096.0`.
     - `qk +0x158` and `scale +0x30` intentionally left untouched so coarse layers (`L08`/`L11`) can never leak future tokens past causal `MASK_NEG = -64.0`.
   - Silicon-verified 24-layer X-ray after unlocking: zero saturation (`0/12,288` S8 elements), all 24 layers `K_cos = 0.9987–0.9999`, `V_cos = 0.9949–0.9998`, `norm_ratio = 0.985–1.015`.

2. **True Zero-Bias `1/256` High-Precision LM-Head (`27.3x` finer than `0.1067`)**:
   - Clears both the Cube weight-record tail `out_zp` and `N04` Cube GLP `+0x170` (`out_zp = 0.0`), paired with `N06` scale `1/256 = 0.00390625` and `bias = 0.0`.

3. **Zero-Leakage Hardware-Exact Real-Split SwiGLU + KV-Eq KL-QAT**:
   - Strictly disjoint training corpus (`1,420` sequences, `834,863` tokens, **`0` 6-gram overlaps** with `cpu_short_prompt_golden.json`, `0` banned camera/PTZ schema terms).
   - **SwiGLU channel equalization** (`W_up * s_m`, `W_down / s_m` with subnormal-safe `req_dn_floor = 1.8e-5`): eliminated `41.5x` channel imbalance and `< 2%` S16 utilization in `L12..L23`.
   - **RoPE-invariant per-channel K/Q & V/O S8 equalization** (`kv_eq_k`, `kv_eq_v`, `[24, 256]` float32) orthogonal to per-layer `alpha_k`/`alpha_v`, applied identically to `prefill.om` (`pos=0` BOS) and `decode.om` (`pos>=1`) for bit-aligned `pos=0` attention sink parity (`norm_ratio = 0.9997–1.0005`).
   - **Real-Split (`prefill.om(pos=0) + decode.om(pos>=1)`) Phase-B GPTQ-QEP** on zero-clip-tax KL-QAT weights (`litelm_v5_zerotax_swiglu_qat_w8.pt`).

---

## 2. Full Real-Board Progression (`[REAL-board]`, Euler Pi 2.0)

| Version | Method | Mode | Forced Top-1 (365) | Free-Gen Exact (11) | `min_cos` | `p05_cos` | `mean_cos` |
|---|---|---|---:|---:|---:|---:|---:|
| Historical ATC | Legacy ATC (`ctx8K/10K/16K`) | Legacy | `353–360` | `3–5 / 11` | `0.975–0.986` | — | — |
| `v1` | Direct W8 + `1/256` head | `FP16-KV` | `349` | `1 / 11` | `0.96774` | `0.98216` | `0.99438` |
| `v2` | QEP+GPTQ + `L09 alpha_k=0.65` | `Native-S8` | `356` | `4 / 11` (PLD `5`) | `0.97310` | `0.98838` | `0.99540` |
| `v3` | Subnormal-exact HW GPTQ | `Native-S8` | `359` | `7 / 11` (PLD `6`) | `0.97511` | `0.98860` | `0.99565` |
| `v4` | + Unlocked `add_mid/rope_q/pv/head` | `Native-S8` | `359` | `5 / 11` (PLD `6`) | `0.97552` | `0.99176` | `0.99694` |
| `v4b` | Pure subnormal-exact GPTQ + clamps | `Native-S8` | `357` | `3 / 11` (PLD `4`) | `0.98565` | `0.99266` | `0.99729` |
| `v5` (`qat_hwexact`) | Real-Split KL-QAT + SwiGLU + KV-Eq | `FP16-KV` / `S8` | `361` / `355` | `7/11` / `3/11` | `0.98686` / `0.98950` | `0.99584` / `0.99568` | `0.99820` / `0.99817` |
| `v5c` (`phase_b_backup`) | Alt QAT finalist | `FP16-KV` / `S8` | `360` / `363` | `8/11` / `9/11` | `0.98210` / `0.98710` | `0.99579` / `0.99542` | `0.99807` / `0.99816` |
| **`v5b` (Champion)** | **Zero-Tax SwiGLU + KV-Eq KL-QAT** | **`Native-S8`** | **`364 / 365`** | **`10/11` (PLD `9/11`)** | **`0.99351`** | **`0.99581`** | **`0.99833`** |

> Note on `[OFFLINE-SIM]` vs `[REAL-board]`: In PyTorch Real-Split offline simulation, `v5` scored `363/365` (`S8`) and `v5b` scored `361/365` (`8/11` free-gen on both `FP16-KV` and `Native-S8`). All three finalists were compiled and evaluated end-to-end on real SS928V100 silicon; `v5b` won decisively on real hardware (`364/365`, `10/11` free-gen exact, `min_cos = 0.99351`, `mean_cos = 0.99833`).

---

## 3. Unified 1K–16K Latency, Warm Prefix Cache & Multi-Turn Verification (`[REAL-board]`)

- **Cold `prefill_b32` (~824 tokens)**: `3,890.8 ms` (`19.1x` faster than legacy ATC `74.5 s`).
- **Warm 810-token shared camera system prefix cache**: `474.1 ms` TTFT (`157x` faster than ATC, `11/11` first-token exact match vs cold prefill).
- **Decode throughput**: `15.14 tok/s` (`Native-S8` baseline), `18.12 tok/s` (`Prompt-Lookup`, peak `19.49 tok/s`).
- **5-Turn 4K Multi-Page Residency (16-page / 16K pool loaded, `MMZ peak = 2,537.4 MB`, `MMZ delta = +0.000 MB`)**:
  - Turn 1 (`837 tok`, 1 page): `pf = 3,837.6 ms`, `dec = 15.37 tok/s`
  - Turn 2 (`1,673 tok`, 2 pages): `pf = 5,045.3 ms`, `dec = 14.47 tok/s`
  - Turn 3 (`2,511 tok`, 3 pages): `pf = 6,008.5 ms`, `dec = 13.67 tok/s`
  - Turn 4 (`3,349 tok`, 4 pages): `pf = 6,995.8 ms`, `dec = 12.97 tok/s`
  - Turn 5 (`4,186 tok`, 5 pages): `pf = 8,349.1 ms`, `dec = 12.34 tok/s`

---

## 4. Reproducing Compilation & Scoring

```bash
export PICO_DONOR_DIR=/path/to/donor_3handle_models
export MINICPM5_STOCK_SAFETENSORS=/path/to/minicpm5-1b/model-00000-of-00001.safetensors
export LITELM_M_SAFETENSORS=/path/to/litelm-m/model.safetensors

PYTHONPATH=experimental python3 -m zero_atc_compiler.repack_litelm_m \
  --v3-bundle work/litelm_v5_zerotax_swiglu_qat_w8.pt \
  --gptq-head \
  --out-dir work/litelm_m_paged

python3 experimental/zero_atc_compiler/score_board_logits.py \
  work/board_v5b/camera11_s8_s16.bin \
  --ref work/camera11_fp32_logits.f16.npy
```

Prebuilt board-verified `.om` assets, manifest, and evidence reports are published in pre-release [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1) and recorded under [`release/camera-agent-paged/`](../release/camera-agent-paged/README.md).
