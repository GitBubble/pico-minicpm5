# 摄像头 Agent（`LiteLM-M`）PagedAttention + QAT + 1-Layer EAGLE-NPU 预发布清单

[English](README.md)

本目录归档预发布版本 [`camera-agent-paged-20261212-r2`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r2)（替代 [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1)，并保持 `r1` 全部 9 个 `v5b` 主模型文件 100% 逐字节不变）的发布清单、SHA-256 校验和、24 层 Native-S8 KV 缩放表、EAGLE-NPU 编译清单及 Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）实板（`[REAL-board]`）评测证据。

## 核心实板结果（`v5b` 冠军主模型 + `LiteLM-M` 专属 EAGLE-NPU）

- **主模型精度（`v5b` Native-S8，与 `r1` 完全一致）**：
  - Gate v3 Teacher-Forced Top-1（`cpu_short_prompt_golden.json`）：**`364 / 365`**（`99.73%`，`10 / 11` 零误差；超过 `>= 362` 门槛）。
  - 独立 Free-Gen 贪婪对齐：**`10 / 11`**（`S8-OFF`）、**`9 / 11`**（`S8-PLD`）、**`11 / 11`** 工具名全对；全 130,560 词表余弦 **`min = 0.99351` / `p05 = 0.99581` / `mean = 0.99833`**。
- **`r2` 新增：`LiteLM-M` 专属零 ATC 1-Layer EAGLE-NPU + 30K 词表树投机（推荐 `eagle_w4_d3_only`）**：
  - **`camera11` 解码吞吐**：**`23.58 tok/s`** 均值（micro `23.40`；**10 个工具调用均值 `24.67 tok/s`**；峰值 **`29.05 tok/s`**，`eagle_w4_d3_hybrid` 峰值 **`29.79 tok/s`**），较 `S8-OFF`（`15.14`）提速 **+55.7%**，较 `S8-PLD`（`18.12`）提速 **+30.1%**。
  - **精度保持**：**`10 / 11`** 语义工具+参数完全一致、**`11 / 11`** 工具名全对、**`9 / 11`** 与 `S8-OFF` 逐 Token 完全一致（仅 2 处 FP32 亚 ULP 平票：`0.0156` 与 `0.0625`）。
  - **810-tok 共享热前缀双池缓存**：TTFT **`503.4 ms`**（仅比纯主模型 `474.1 ms` 增 `+29.3 ms`，较历史 ATC `74.5 s` 提速 **148×**），热前缀解码 **`23.83 tok/s`**。
  - **1K→4K 跨页多轮（16K 双池常驻，纯 EAGLE `pld=0`）**：`822 → 3,736` tok 跨 4 页实板 **`26.62 → 23.38 → 19.10 → 17.70 → 17.28 tok/s`**（对比 `S8-OFF` **1.36×–1.73×**），峰值 MMZ **`2,621.4 MB`**，释放后 **`MMZ delta = +0.000 MB`**。
  - **额外开销**：推荐 W4 套件仅增 **`40.79 MiB`** 磁盘与 **`+78.9 MB`** MMZ（`2,417.5 → 2,496.4 MB`）。

下载资产校验：`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`。详见 [`docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md)。
