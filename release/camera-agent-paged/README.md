# Camera-Agent (`LiteLM-M`) PagedAttention + QAT + 1-Layer EAGLE-NPU Release Manifest (`r3`)

[中文](README.zh-CN.md)

This directory pins the release manifest, SHA-256 digests, per-layer Native-S8 KV scales, EAGLE-NPU compilation metadata, and `[REAL-board]` Euler Pi 2.0 (Hi3403 / SS928V100, `SS928V100_SDK_V2.0.2.2`) verification records for pre-release [`camera-agent-paged-20261212-r3`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r3) (superseding [`camera-agent-paged-20261212-r2`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r2) while keeping all 14 `.om`/`.bin`/`.json` model files **100% bit-identical** — zero model recompilation required).

## Headline `[REAL-board]` Results (`r3` Lean Runtime + Tile-15 Anchoring + 16K Plan-A Adaptive EAGLE)

- **Target Fidelity (`v5b` Native-S8, bit-identical to `r1`/`r2`)**:
  - Gate v3 Forced Top-1 (`cpu_short_prompt_golden.json`): **`364 / 365`** (`99.73%`, `10 / 11` exact cases; exceeds `>= 362` threshold).
  - Full 130,560-vocab cosine vs CPU FP32: **`min = 0.99351` / `p05 = 0.99581` / `mean = 0.99833`**.
- **NEW in `r3` — Lean `decode_s8_om=None` + Tile-15 (`slot 1016`) Anchoring + Optimal-Stopping Adaptive Depth (`d=1..7`) + 16K Plan-A**:
  - **`-704.2 MB` MMZ Reduction (`decode_s8_om=None`)**: 6-page peak **`1,792.2 MB`** (vs `2,496.4 MB` in `r2`), **16K Plan-A** (`max_pool_pages=18`, `max_active_pages=16`, `sink_pages=1`) peak **`1,942.1 MB / 5,888 MB`**, **`MMZ delta = +0.000 MB`** across all runs.
  - **`180.3 ms` Warm 810-Token TTFT (`2.79×` faster than `r2`, `413×` vs legacy ATC)**: Native `register_static_prefix` / zero-copy `reset_session_to_prefix` (`1.29 ms` reset via `O(delta)` `PromptLookupDrafter.truncate()`) + C-accelerated 4 KiB staged KV copy/scatter (`libfast_spec.so`).
  - **Silicon Tile-15 Anchoring (`slot 1016..1023`)**: Eliminates DPICO 64-slot FP16 reduction-order drift against `decode_s1` (`h_cos = 1.0000000, h_max = 0.0000, tot_K = 0/6144` on Case 3), restoring **`+2 / 11` exactness across every depth** (`d=4`: **`10 / 11` exact**; `T2` adaptive: **`9 / 11` exact, `10 / 11` semantic tool+params, `11 / 11` tool names**).
  - **Higher `camera11` Throughput (`T2_xtight_w2`, Recommended)**: **`25.00 tok/s`** macro (`24.82` micro; **`26.18 tok/s`** across 10 tool calls; **`32.26 tok/s`** peak; **`13.26 tok/s`** Case 5 refusal; `3.16` mean EAGLE calls / `19.7 ms` draft; **97.0% NPU utilization**).
  - **Full 1K → 10K → 16K Cap → 17K Eviction → Reset Lifecycle (`Plan A`)**: Dynamic page growth (`1 → 4 → 8 → 10 → 16 → 16 evicted=1 → reset 1`) with Page 0 `<1K` system prompt pinned on both 24L target & 1L EAGLE pools (`eagle_synced = True` throughout):
    - `1K`: `26.64 tok/s` (`ttft 197.2 ms`) → `4K`: `14.07–16.36` → `8K`: `8.36` → **`10K` standard**: **`7.47–14.15 tok/s`** (**`1.65×–3.12×`** vs 10K `off` `4.53 tok/s`) → **`16K` cap**: **`6.02 tok/s`** → **`17K` post-eviction**: **`5.71 tok/s`** → reset back to `1K`: **`180.8 ms` TTFT / `27.06 tok/s`**.

## Files in This Directory

- `camera-agent-paged-manifest.v1.json`: Machine-readable asset, configuration & board qualification manifest (`camera_dispatch_allowed: false`).
- `SHA256SUMS.camera-agent-paged`: Exact SHA-256 verification list for all 16 release assets (`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`).
- `litelm_kv_s8_scales.json`: Calibrated 24-layer K/V S8 quantization scales.
- `litelm_m_final_board_summary.json` & `board_v5b_camera11_{s8,fp16}_{report,cosine}.json`: Preserved `v5b` `[REAL-board]` target reports.
- `litelm_eagle_final_summary.json`, `board_v5b_eagle_camera11_report.json`, `board_v5b_eagle_4k_multiturn.json`, & `litelm_eagle_compile_manifest.json`: Preserved `r2` EAGLE-NPU reports & compiler manifest.
- `board_v5b_phase1_runtime_opt.json`, `board_v5b_phase2_summary.json`, `board_v5b_phase2_camera11_final.json`, `board_v5b_phase2_4k_multiturn.json`, `board_v5b_16k_dynamic_plan_a.json`, & `board_v5b_10k_semantic_check.json`: New `r3` `[REAL-board]` optimization, Tile-15, adaptive depth, and 1K–17K Plan-A lifecycle reports.

See [`docs/CAMERA_AGENT_ZERO_ATC_QAT.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.md) for full configuration tables, methodology, and reproduction commands.
