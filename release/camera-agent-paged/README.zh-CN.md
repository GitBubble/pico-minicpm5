# 摄像头 Agent（`LiteLM-M`）PagedAttention + QAT 预发布清单

[English](README.md)

本目录归档预发布版本 [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1) 的发布清单、SHA-256 校验和、24 层 Native-S8 KV 缩放表及 Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）实板（`[REAL-board]`）评测证据。

## 核心实板结果（`v5b` 冠军，`Native-S8` 统一 1K–16K 引擎）

- **Gate v3 Teacher-Forced Top-1（`cpu_short_prompt_golden.json`）**：**`364 / 365`**（`99.73%`，`10 / 11` 零误差；超过 `>= 362` 门槛）。
- **独立 Free-Gen 贪婪逐 Token 对齐**：**`10 / 11`**（`S8-OFF`）、**`9 / 11`**（`S8-PLD`）、**`11 / 11`** 工具名全对。
- **全 130,560 词表余弦（对比 CPU FP32）**：**`min = 0.99351`**、**`p05 = 0.99581`**、**`p50 = 0.99852`**、**`mean = 0.99833`**。
- **速度与内存**：冷预填 `prefill_b32` **`3,890.8 ms`**（较历史 ATC 提速 `19.1×`），810-tok 共享热前缀 TTFT **`474.1 ms`**（提速 `157×`，`11/11` 对齐冷启动），解码 **`15.14 tok/s`**（`S8-OFF`）/ **`18.12 tok/s`**（`S8-PLD`，峰值 `19.49`），16K 池连续 5 轮 4K 跨页 **`MMZ delta = +0.000 MB`**。

下载资产校验：`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`。详见 [`docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md)。
