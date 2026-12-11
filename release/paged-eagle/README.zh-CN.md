# Native-S8 PagedAttention + 1-Layer EAGLE-NPU 实测证据与发布清单

[English](README.md)

本目录保存 **Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）** 上
零 ATC Native-S8 PagedAttention、B32 预填充、Prompt-Lookup 与 1-Layer EAGLE-NPU
的板端实测记录与内容寻址清单。

## 证据文件清单

| 文件 | 覆盖范围 | 来源标注 |
|---|---|---|
| [`phase5_eagle_final_results.json`](phase5_eagle_final_results.json) | 11 题严格留出集 + 4K 大海捞针（`QUARTZ-8419`）+ 多轮 T2（`TTFT 372.6 ms`，`eagle_synced=True`）官方实板结果 | **`[REAL-board]`** Euler Pi 2.0 |
| [`phase3_combo_results.json`](phase3_combo_results.json) | Native-S8 分页 + B32 预填充（1K `266.5 tok/s` / 4K `119.2 tok/s`）+ Prompt-Lookup（1K RAG/代码编辑 `75.7 tok/s`，4K RAG `37.5 tok/s`） | **`[REAL-board]`** Euler Pi 2.0 |
| [`phase4_20tps_v2_results.json`](phase4_20tps_v2_results.json) | Phase-4 Medusa-5 V2b 板端消融对比（同 6 题均值 `15.71 tok/s`，已被 Phase-5 EAGLE-NPU `17.30 tok/s` 超越） | **`[REAL-board]`** Euler Pi 2.0 |
| [`eagle1l_oracle_eval.json`](eagle1l_oracle_eval.json) | 11 题严格留出集离线 Oracle 评估（FP16 对比 W4-PLUT + S8 KV） | **`[OFFLINE-ORACLE]`** |
| [`draft_vocab_coverage.json`](draft_vocab_coverage.json) | 零泄漏 `V_draft = 30,720` 草稿词表覆盖率（`val_onpol 97.58%`、`val_tf 93.80%`、11 题留出集 `95.74%`） | **`[OFFLINE-ORACLE]`** |
| [`kv_s8_scales.json`](kv_s8_scales.json) | 24 层标定 S8 K/V 量化因子 | 共享配置 |
| [`paged-eagle-manifest.v1.json`](paged-eagle-manifest.v1.json) 与 [`SHA256SUMS.paged-eagle`](SHA256SUMS.paged-eagle) | 预发布版本 `paged-eagle-20261211-r1` 全部 11 个二进制资产的精确字节数与 SHA-256（总计 `2.270 GiB`） | 发布契约 |

架构细节与板端部署命令详见
[`docs/PAGED_ATTENTION_AND_EAGLE_NPU.zh-CN.md`](../../docs/PAGED_ATTENTION_AND_EAGLE_NPU.zh-CN.md)。
