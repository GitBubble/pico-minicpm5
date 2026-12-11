# Native-S8 PagedAttention + 1-Layer EAGLE-NPU Evidence & Manifest

[中文](README.zh-CN.md)

Content-addressed release manifest and real-board qualification/benchmark
records for the Zero-ATC Native-S8 PagedAttention, B32 Prefill, Prompt-Lookup,
and 1-Layer EAGLE-NPU stack on **Euler Pi 2.0** (Hi3403 / SS928V100,
`SS928V100_SDK_V2.0.2.2`).

## Evidence files

| File | Scope | Source |
|---|---|---|
| [`phase5_eagle_final_results.json`](phase5_eagle_final_results.json) | Official 11-prompt held-out + 4K needle QA (`QUARTZ-8419`) + Multi-Turn T2 (`TTFT 372.6 ms`, `eagle_synced=True`) | **`[REAL-board]`** Euler Pi 2.0 |
| [`phase3_combo_results.json`](phase3_combo_results.json) | Native-S8 Paged + B32 Prefill (`266.5 tok/s @ 1K`, `119.2 tok/s @ 4K`) + Prompt-Lookup (`75.7 tok/s` 1K RAG/code-edit, `37.5 tok/s` 4K RAG) | **`[REAL-board]`** Euler Pi 2.0 |
| [`phase4_20tps_v2_results.json`](phase4_20tps_v2_results.json) | Phase-4 Medusa-5 V2b ablation on board (`15.71 tok/s` 6-prompt mean, superseded by Phase-5 EAGLE-NPU `17.30 tok/s`) | **`[REAL-board]`** Euler Pi 2.0 |
| [`eagle1l_oracle_eval.json`](eagle1l_oracle_eval.json) | 11-prompt held-out offline oracle simulation (FP16 vs W4-PLUT + S8 KV) | **`[OFFLINE-ORACLE]`** |
| [`draft_vocab_coverage.json`](draft_vocab_coverage.json) | Zero-leakage `V_draft = 30,720` coverage across `val_onpol` (`97.58%`), `val_tf` (`93.80%`), and 11 held-out prompts (`95.74%`) | **`[OFFLINE-ORACLE]`** |
| [`kv_s8_scales.json`](kv_s8_scales.json) | Calibrated per-layer S8 K/V quantization scales (`24` layers) | Shared config |
| [`paged-eagle-manifest.v1.json`](paged-eagle-manifest.v1.json) & [`SHA256SUMS.paged-eagle`](SHA256SUMS.paged-eagle) | Exact byte sizes and SHA-256 digests of all 11 pre-release binary assets (`paged-eagle-20261211-r1`, `2.270 GiB` total) | Release contract |

See [`docs/PAGED_ATTENTION_AND_EAGLE_NPU.md`](../../docs/PAGED_ATTENTION_AND_EAGLE_NPU.md)
for full architecture details and deployment instructions.
