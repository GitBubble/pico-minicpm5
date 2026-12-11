# Native-S8 PagedAttention, B32 Prefill & Zero-ATC 1-Layer EAGLE-NPU on Hi3403 / SS928V100

[中文](PAGED_ATTENTION_AND_EAGLE_NPU.zh-CN.md)

This document records the architecture, binary compilation contract, runtime
design, and real-board measurements for extending MiniCPM5-1B on Euler Pi 2.0
(Hi3403 / SS928V100, `SS928V100_SDK_V2.0.2.2`, 5.88 GB MMZ) from static-window
S1 decoding (`9.96 tok/s @ ctx1024`, `79.5 ms/tok` S1 prompt ingestion) to:

- **Native-S8 PagedAttention (4K–16K+ active context, 32K physical page pool)**
  with SHA-256 hierarchical automatic prefix caching and sink-preserving
  sliding-window eviction;
- **Batch-32 Native Prefill (`prefill_b32_paged16k_s8.om`)** reaching
  **`266.5 tok/s` @ 1K** and **`119.2 tok/s` @ 4K** (`12.7×–21.2×` faster than
  S1 ingestion);
- **Lossless Prompt-Lookup Speculative Decoding (`pld`)** reaching
  **`75.7 tok/s`** on 1K RAG / code-edit and **`37.5 tok/s`** on 4K RAG;
- **Zero-ATC 1-Layer EAGLE-NPU + 30K Pruned-Vocab W4-PLUT Draft Head +
  Freestanding Cortex-A55 C Accelerator (`libfast_spec.so`)** reaching
  **`22.56 tok/s`** mean on Code (`code_lru 23.41`, `code_sort_zh 21.72`),
  **`20.05 tok/s`** mean on Reasoning, **`17.63 tok/s`** across 11 strictly
  held-out prompts, **`15.10 tok/s`** on 4K long-context needle QA, and
  **`17.62 tok/s`** on multi-turn Turn-2 continuation (`TTFT 372.6 ms`).

Unless explicitly marked **`[OFFLINE-ORACLE]`**, every measurement below is a
**`[REAL-board]`** Euler Pi 2.0 run with exact `MMZ delta = +0.00 MB` after
session teardown. Evidence JSONs live in
[`release/paged-eagle/`](../release/paged-eagle/README.md).

---

## 1. Architecture Overview

Instead of compiling separate static-context `decode.ctx{4096,8192,16384}.om`
graphs (which grow workspace linearly up to `411.7 MiB` and scan the full
allocated KV window on every token), all inference shares one dynamic
**Native-S8 Paged KV Pool** (`1,023` tokens per physical page, `11.99 MiB` per
24-layer page, `32` pages = `32,736` tokens in `383.8 MiB` MMZ):

```text
User prompt / Multi-turn history
  │ SHA-256 chained page-hash lookup (zero recompute on prefix hits)
  ▼
prefill_b32_paged16k_s8.om (B=32, 266.5 tok/s @ 1K, 119.2 tok/s @ 4K)
  + verify_b8_paged16k_s8.om (B=8 tail / short Turn-2 prefill)
  │ writes Native-S8 K/V pages directly into shared PagedKVPoolS8
  ▼
Speculative Draft Stage (selects automatically per step):
  ├─ PromptLookupDrafter (O(1) multi-gram n=5..2, <0.05 ms CPU, 0 MB MMZ)
  └─ 1-Layer EAGLE-NPU (eagle_b8_s8_{w4,hybrid,w8}.om, 33.04M params, S8 KV)
       + head_draft_30k_w4.om (V_draft=30,720 W4-PLUT, 2.21 ms NPU)
       + libfast_spec.so (freestanding Cortex-A55 C/NEON, 16.5 KB, zero libc)
  ▼
Exact W8 Parallel Verification (100% lossless target distribution):
  verify_b8_paged16k_s8.om (1K: 72.2 ms, 4K: 113.6 ms)
  + head_flat_b8.om (W8 exact 130,560-vocab argmax, 14.55 ms NPU + ~1.6 ms C)
  └─ Adaptive fallback to decode_paged16k_s8.om (B=1, 1K: 56.1 ms, 4K: 69.0 ms)
```

---

## 2. Zero-ATC PICO ISA Binary Compilation

All new `.om` executables are built in seconds directly from qualified donor
OMs (`decode.om`, `head_flat.om`, `layer0_ctx256.om`) by the self-contained
compilers under [`experimental/zero_atc_compiler/`](../experimental/zero_atc_compiler/README.md).
Every generated instruction stream enforces all silicon-verified DPICO V100/V101
invariants (`pico_isa.py`):

1. Non-branch 64-bit instruction words carry **even bit parity** (`bit63 = popcount(w[62:0]) & 1`).
2. Conditional branches (`jc` `0x25`, `jnc` `0x26`) require `bit63 = 1`; unconditional `jmp` (`0x24`) requires `bit63 = 0`.
3. Total instruction-stream word count is even (16-byte aligned).
4. Physical MMZ addresses on Euler Pi cross the 4 GiB boundary (`0xD0000000..0x23FFFFFFF`): every paged address calculation uses explicit unsigned carry into `spr19`.
5. `param_head` is 16-byte aligned and all Item-TLV stream offsets, `tmp_buf_size`, and EOF footers are updated consistently.

### Model Inventory & Silicon Parity (`[REAL-board]`)

| Model | Size | NPU Latency (`1K` / `4K` / `16K`) | Silicon Numeric Parity | Role |
|---|---:|---|---|---|
| `decode_paged16k_s8.om` | 655.3 MiB | `56.1 / 69.0 / 119.9 ms` | S8 paged exact | B=1 Native-S8 paged decode |
| `verify_b8_paged16k_s8.om` | 656.6 MiB | `72.2 / 113.6 / — ms` | 100% W8 lossless | B=8 tree / speculative verifier & short prefill |
| `prefill_b32_paged16k_s8.om` | 657.1 MiB | `266.5 / 119.2 / 37.7 tok/s` | 8K needle exact (`COBALT-5192`) | B=32 native paged prefill |
| `head_flat_b8.om` | 193.3 MiB | `14.55 ms` (for `k=1..8`) | 100% W8 exact | Batch-8 verifier LM head + 128-block Q8 max header |
| `head_draft_30k_w4.om` | 23.0 MiB | `2.21 ms` (4.3× vs 130K) | `w_cos=0.99338`, 30/30 block-max exact | 30,720-vocab A16W4-PLUT draft LM head |
| `eagle_b8_s8_w4.om` | 17.7 MiB | `2.84 / 4.56 ms` | `cos = 0.969–0.973` | 1-Layer EAGLE-NPU drafter (fastest default) |
| `eagle_b8_s8_hybrid.om` | 24.4 MiB | `3.24 / 4.96 ms` | `cos = 0.989–0.991` | 1-Layer EAGLE-NPU (W8 Attn + W4 MLP) |
| `eagle_b8_s8_w8.om` | 34.5 MiB | `3.83 / 5.60 ms` | `cos = 0.9985–0.9988` | 1-Layer EAGLE-NPU (full W8 precision) |

Total resident MMZ with full Phase-3 + Phase-5 EAGLE stack loaded (`decode_s8` +
`verify_b8` + `prefill_b32` + `head_flat_b8` + `eagle_w4` + `head_draft_30k_w4`
+ 32K S8 KV pool): **`2,621.4 MB / 5,888 MB`** (`+84 MB` over `off`; teardown
`MMZ delta = +0.00 MB`).

---

## 3. 1-Layer EAGLE-NPU & 30K Pruned Draft Vocabulary

### Architecture (`experimental/eagle_train/eagle_model.py`)
`Eagle1LayerDrafter` (`33,036,288` parameters — `3.2×` smaller than our Phase-4
`DualStreamMedusa5` 106.2M baseline) maps 1:1 to MiniCPM5-1B Layer 23:

- **Scale-invariant Dual Linear Fusion**: `x = fc_h(unit_rmsnorm(h) * norm_h) + fc_e(unit_rmsnorm(e) * norm_e)`
- **1-Layer GQA(16/2, `head_dim=128`) Transformer Block** with `rope_theta = 5e6`, standard `+1.0` residual, and its own Native-S8 `EaglePagedKVPoolS8` (`0.52 MiB` per 1,023-token page, SHA-256 prefix-cached with +1 token-shift alignment).
- **Exact runtime `pos_ids` convention**: pair `(h_i, emb(x_{i+1}))` always uses `pos_ids = i`, where `h_i` is the pre-final-norm Layer-23 hidden state.

### Hardware-Aligned `V_draft = 30,720` Vocabulary (`draft_vocab_coverage.json`)
`30,720 = 192 × 160` (W4-PLUT chunk width) `= 120 × 256` (transpose tile) `= 30 × 1024` (on-NPU block-max). Built strictly from training-split MiniCPM5 expected soft probabilities + filtered corpora (zero overlap with validation or held-out prompts):

| `V_draft` | `val_onpol` (7,073) | `val_tf` (20,254) | 11-Prompt Held-Out Micro | `zh_chat` | `reasoning` | `en_chat` | `code` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15,360 | 93.23% | 86.13% | 89.66% | 90.21% | 95.31% | 87.66% | 87.19% |
| 20,480 | 95.19% | 89.66% | 92.50% | 92.92% | 95.62% | 92.19% | 89.38% |
| **30,720** | **97.58%** | **93.80%** | **95.74%** | **98.54%** | **98.12%** | **93.91%** | **92.81%** |

### Zero-Leakage Training & Gate-0 Verification
- Dataset: `732,154` contiguous tokens across `2,778` sequences (`1,128` on-policy greedy rollouts including `189` two-turn dialogues + `1,650` EN/ZH/Python TF chunks); strict 6-gram overlap against all 11 held-out prompts = **`0`**.
- Gate-0 parallel `K=4` TTT vs sequential KV-cache rollout: `max_abs_diff = 1.19e-6` (MPS) / `7.39e-6` (CPU); `Analytic30KDistill` gradcheck `1.86e-9`.
- Best checkpoint (Epoch 12/14, `val_onpol` vs true full-130,560 greedy targets):
  `k0 = 51.52% / 62.48%`, `k1 = 44.41% / 55.52%`, `k2 = 43.08% / 53.34%`, `k3 = 42.57% / 52.59%` (Top-1 / Top-2).

---

## 4. Freestanding Cortex-A55 C Accelerator (`app/native/fast_spec.c`)

On Euler Pi's quad-core Cortex-A55, pure Python post-processing of 130K/30K
logits, RoPE matrices, masks, and S8 KV scatter consumed ~30 ms per step.
`app/native/fast_spec.c` compiles into a **16.5 KB zero-libc, zero-SDK
freestanding AArch64 shared object** (`app/bin/libfast_spec.so`, `SHA-256:
5ea0c7d9...`) using standard LLVM `clang --target=aarch64-linux-gnu -O3
-mcpu=cortex-a55 -ffreestanding -nostdlib`:

- Cuts `head_flat_b8` total step time to **`16.2 ms`** (`14.55 ms` NPU + `~1.6 ms` C postproc, zero cache-invalidate ioctls).
- Cuts 3-step W4 EAGLE + 30K Head draft latency from `50.5 ms` (initial Python) to **`17.8–19.8 ms`** (`2.7×` speedup).
- Keeps a 100% pure-Python fallback in `app/src/paged/fast_spec_loader.py` when the `.so` is absent.

---

## 5. End-to-End Real-Board Results (`[REAL-board]`)

All results below are measured directly on Euler Pi 2.0 (Hi3403 / SS928V100).

### A. Phase-3 Native-S8 Paged + B32 Prefill + Prompt-Lookup (`phase3_combo_results.json`)

| Scenario | Baseline S8 `off` | Prompt-Lookup (`adaptive`) | Speedup | Exact Match | Notes |
|---|---:|---:|---:|---|---|
| 1K RAG extraction | `14.31 tok/s` | **`75.68 tok/s`** | `5.29×` | `110/110` | Lossless W8 |
| 1K Code edit (`code_edit`) | `14.31 tok/s` | **`75.71 tok/s`** | `5.29×` | `110/110` | Lossless W8 |
| 4K Long-Doc RAG | `11.77 tok/s` | **`37.46 tok/s`** | `3.18×` | `110/110` | Prefix-cached TTFT `28.7 s → 8.99 s` |
| 4K Multi-Turn T2 / T3 | `11.77 tok/s` | **`27.06 tok/s`** (T3) | `2.30×` | Exact | Turn-2 TTFT **`639.8 ms`** |
| Open chat (no n-gram hit) | `13.96 tok/s` | `14.00 tok/s` | `1.00×` | `64/64` | Zero negative overhead |

### B. Phase-5 1-Layer EAGLE-NPU on 11 Strictly Held-Out Prompts + 4K + Multi-Turn (`phase5_eagle_final_results.json`)

Default configuration: `eagle_w4_d3_adapt` (`eagle_b8_s8_w4.om` + `head_draft_30k_w4.om` + `libfast_spec.so`, `max_depth=3`, `W8` exact verification).

| Category / Scenario | `v0.2.1` S1 | Paged-S8 `off` | Phase-4 Medusa V2b | **Phase-5 EAGLE-NPU** | Speedup vs `off` / `v0.2.1` |
|---|---:|---:|---:|---:|---:|
| **Code mean** (`code_lru`, `code_sort_zh`) | `9.96` | `14.27` | `21.67` (`code_lru`) | **`22.56 tok/s`** (`23.41` / `21.72`) | `1.58×` / `2.27×` |
| **Reasoning mean** (`math_pool_zh`, `math_train_en`) | `9.96` | `14.28` | `16.41` (`math_train`) | **`20.05 tok/s`** (`20.67` / `19.42`) | `1.40×` / `2.01×` |
| **EN Chat mean** (4 prompts) | `9.96` | `14.26` | `14.92` (2 prompts) | **`15.77 tok/s`** (`14.76–17.15`) | `1.11×` / `1.58×` |
| **ZH Chat mean** (3 prompts) | `9.96` | `14.27` | `13.17` (2 prompts) | **`15.22 tok/s`** (W8 `zh_db 17.72`) | `1.07×` / `1.53×` |
| **11-Prompt Held-Out Mean** | `9.96` | `14.27` | — | **`17.63 tok/s`** | `1.24×` / `1.77×` |
| **Phase-4 Shared 6-Prompt Mean** | `9.96` | `14.27` | `15.71` | **`17.30 tok/s`** (`+1.59`) | `1.21×` / `1.74×` |
| **4K Long-Context Needle QA (5,254 tok, 6 pages)** | `7.81` | `11.01` | `15.18` (`15.61` EMA) | **`12.99` / `15.10 tok/s` (EMA)** | `1.37×` / `1.93×` (`QUARTZ-8419` exact) |
| **Multi-Turn T2 (Prefix-Cache Hit)** | — | — | — | **`17.62 tok/s`**, TTFT `372.6 ms` | `eagle_synced = True` |

*Note on `code_lru` at 112 tokens*: `24.81 tok/s` (`[REAL-board]`). Offline
11-prompt oracle reference (`[OFFLINE-ORACLE]`) is preserved separately in
[`release/paged-eagle/eagle1l_oracle_eval.json`](../release/paged-eagle/eagle1l_oracle_eval.json).

---

## 6. Deployment on Euler Pi 2.0

Download the pre-release binary assets from
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
into a standard `pico-minicpm5` deployment (which already supplies
`models/prefill.om`, `assets/token_embedding.f16.bin`, `assets/tokenizer.json`,
and `app/lib/`):

```bash
mkdir -p models/paged
gh release download paged-eagle-20261211-r1 --repo GitBubble/pico-minicpm5 \
  --dir models/paged \
  --pattern 'decode_paged16k_s8.om' \
  --pattern 'verify_b8_paged16k_s8.om' \
  --pattern 'prefill_b32_paged16k_s8.om' \
  --pattern 'head_flat_b8.om' \
  --pattern 'eagle_b8_s8_w4.om' \
  --pattern 'head_draft_30k_w4.om' \
  --pattern 'draft_vocab_ids_30720.bin' \
  --pattern 'kv_s8_scales.json' \
  --pattern 'SHA256SUMS.paged-eagle'

(cd models/paged && sha256sum -c --ignore-missing SHA256SUMS.paged-eagle)

# Interactive multi-turn REPL with Native-S8 Paged + B32 Prefill + 1-Layer EAGLE-NPU
./app/paged_chat.sh --chat

# Single-prompt run (switch --spec-mode adaptive for zero-MMZ PLD, or --eagle-variant w8)
./app/paged_chat.sh --prompt 'Write a Python LRU cache class.' --max-new-tokens 128
```
