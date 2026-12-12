# Camera-Agent (`LiteLM-M`) PagedAttention + QAT Pre-release Manifest

[中文](README.zh-CN.md)

This directory pins the release manifest, SHA-256 digests, per-layer Native-S8 KV scales, and `[REAL-board]` Euler Pi 2.0 (Hi3403 / SS928V100, `SS928V100_SDK_V2.0.2.2`) verification records for pre-release [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1).

## Headline `[REAL-board]` Results (`v5b` Champion, `Native-S8`)

- **Gate v3 Forced Top-1 (`cpu_short_prompt_golden.json`)**: **`364 / 365`** (`99.73%`, `10 / 11` exact cases; exceeds `>= 362` threshold on reference board).
- **Independent Free-Gen Greedy Parity**: **`10 / 11`** (`S8-OFF`), **`9 / 11`** (`S8-PLD`), **`11 / 11`** exact tool names.
- **Full 130,560-Vocab Cosine vs CPU FP32**: **`min = 0.99351`**, **`p05 = 0.99581`**, **`p50 = 0.99852`**, **`mean = 0.99833`**.
- **Latency & Speed**: Cold `prefill_b32` **`3,890.8 ms`** (`19.1x` vs legacy ATC `74.5 s`), Warm 810-tok shared prefix TTFT **`474.1 ms`** (`157x` vs ATC, `11/11` exact vs cold), Decode **`15.14 tok/s`** (`S8-OFF`) / **`18.12 tok/s`** (`S8-PLD`, peak `19.49 tok/s`).
- **Unified 1K–16K Residency**: Verified up to `4,186` tokens across 5 turns / 5 pages with a 16-page (`16K`) pool loaded (`MMZ delta = +0.000 MB`).

## Files in This Directory

- `camera-agent-paged-manifest.v1.json`: Machine-readable asset & board qualification manifest (`camera_dispatch_allowed: false`).
- `SHA256SUMS.camera-agent-paged`: Exact SHA-256 verification list for every release asset (`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`).
- `litelm_kv_s8_scales.json`: Calibrated 24-layer K/V S8 quantization scales.
- `litelm_m_final_board_summary.json`: Consolidated `[REAL-board]` progression (`ATC` -> `v1..v5b`).
- `board_v5b_camera11_s8_report.json` & `board_v5b_camera11_s8_cosine.json`: Raw Native-S8 board run & 130,560-vocab cosine report.
- `board_v5b_camera11_fp16_report.json` & `board_v5b_camera11_fp16_cosine.json`: Raw FP16-KV board run & 130,560-vocab cosine report.

See [`docs/CAMERA_AGENT_ZERO_ATC_QAT.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.md) for full methodology and reproduction commands.
