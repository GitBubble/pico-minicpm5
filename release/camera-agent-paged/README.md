# Camera-Agent (`LiteLM-M`) PagedAttention + QAT + 1-Layer EAGLE-NPU Pre-release Manifest

[中文](README.zh-CN.md)

This directory pins the release manifest, SHA-256 digests, per-layer Native-S8 KV scales, EAGLE-NPU compilation metadata, and `[REAL-board]` Euler Pi 2.0 (Hi3403 / SS928V100, `SS928V100_SDK_V2.0.2.2`) verification records for pre-release [`camera-agent-paged-20261212-r2`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r2) (superseding [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1) while keeping all 9 `v5b` target model files 100% bit-identical).

## Headline `[REAL-board]` Results (`v5b` Target + Dedicated `LiteLM-M` EAGLE-NPU)

- **Target Fidelity (`v5b` Native-S8, unchanged from `r1`)**:
  - Gate v3 Forced Top-1 (`cpu_short_prompt_golden.json`): **`364 / 365`** (`99.73%`, `10 / 11` exact cases; exceeds `>= 362` threshold).
  - Independent Free-Gen Greedy Parity: **`10 / 11`** (`S8-OFF`), **`9 / 11`** (`S8-PLD`), **`11 / 11`** exact tool names; full 130,560-vocab cosine **`min = 0.99351` / `p05 = 0.99581` / `mean = 0.99833`**.
- **NEW in `r2` — Dedicated `LiteLM-M` Zero-ATC 1-Layer EAGLE-NPU + 30K Draft Vocab (`eagle_w4_d3_only`, recommended)**:
  - **`camera11` Decode**: **`23.58 tok/s`** macro (`23.40` micro; **`24.67 tok/s`** across 10 tool-calling cases; **`29.05 tok/s`** peak; `29.79 tok/s` peak with `eagle_w4_d3_hybrid`), **+55.7%** over `S8-OFF` (`15.14 tok/s`) and **+30.1%** over `S8-PLD` (`18.12 tok/s`).
  - **Parity**: **`10 / 11`** semantic tool+parameter exact, **`11 / 11`** tool-name exact, **`9 / 11`** bit-exact vs `S8-OFF` (only 2 sub-ULP FP32 ties: `0.0156` & `0.0625`).
  - **Warm 810-tok Dual-KV Prefix Cache**: **`503.4 ms`** TTFT (`+29.3 ms` vs target-only `474.1 ms`; `148x` faster than legacy ATC `74.5 s`), **`23.83 tok/s`** warm decode.
  - **1K–4K Multi-Page Residency (`16K` dual pool loaded, pure EAGLE `pld=0`)**: `26.62 -> 23.38 -> 19.10 -> 17.70 -> 17.28 tok/s` across `822 -> 3,736` tokens / 4 pages (**1.36x–1.73x** vs `S8-OFF`), **`MMZ peak = 2,621.4 MB`**, **`MMZ delta = +0.000 MB`**.
  - **Additional Footprint**: Only **`+40.79 MiB`** disk (`litelm_eagle_b8_s8_w4.om` + `litelm_head_draft_30k_w4.om` + `litelm_draft_vocab_ids_30720.bin`) and **`+78.9 MB`** MMZ (`2,417.5 -> 2,496.4 MB`).

## Files in This Directory

- `camera-agent-paged-manifest.v1.json`: Machine-readable asset & board qualification manifest (`camera_dispatch_allowed: false`).
- `SHA256SUMS.camera-agent-paged`: Exact SHA-256 verification list for all 15 release assets (`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`).
- `litelm_kv_s8_scales.json`: Calibrated 24-layer K/V S8 quantization scales.
- `litelm_m_final_board_summary.json` & `board_v5b_camera11_{s8,fp16}_{report,cosine}.json`: Preserved `v5b` `[REAL-board]` target reports.
- `litelm_eagle_final_summary.json`, `board_v5b_eagle_camera11_report.json`, `board_v5b_eagle_4k_multiturn.json`, & `litelm_eagle_compile_manifest.json`: Dedicated `LiteLM-M` EAGLE-NPU `[REAL-board]` reports and compiler manifest.

See [`docs/CAMERA_AGENT_ZERO_ATC_QAT.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.md) for full methodology and reproduction commands.
