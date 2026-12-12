# 摄像头 Agent（`LiteLM-M`）PagedAttention + QAT + 1-Layer EAGLE-NPU 发布清单（`r3`）

[English](README.md)

本目录归档预发布版本 [`camera-agent-paged-20261212-r3`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r3)（替代 [`camera-agent-paged-20261212-r2`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r2)，保持全部 14 个 `.om`/`.bin`/`.json` 模型与词表文件 **100% 逐字节不变**，无需重新编译模型）的发布清单、SHA-256 校验和及 Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）全量 `[REAL-board]` 实板评测证据。

## 核心实板结果（`r3` 瘦身运行时 + Tile-15 锚定 + 16K 方案 A 动态自适应 EAGLE）

- **主模型精度（`v5b` Native-S8，与 `r1`/`r2` 完全一致）**：
  - Gate v3 Teacher-Forced Top-1：`364 / 365`（`99.73%`，`10 / 11` 零误差）；全 130,560 词表余弦 **`min = 0.99351` / `p05 = 0.99581` / `mean = 0.99833`**。
- **`r3` 全面升级（零模型重编）**：
  - **MMZ 峰值直降 `-704.2 MB`（`decode_s8_om=None`）**：6 页峰值 **`1,792.2 MB`**（对比 `r2` `2,496.4 MB`），**16K 方案 A**（`max_pool_pages=18`、`max_active_pages=16`、`sink_pages=1`）峰值仅 **`1,942.1 MB / 5,888 MB`**，全流程 **`MMZ delta = +0.000 MB`**。
  - **810-tok 暖首字延迟降至 `180.3 ms`（较 `r2` 提速 `2.79×`，较历史 ATC 提速 `413×`）**：新增原生双池 `register_static_prefix` / 零拷贝 `reset_session_to_prefix`（`O(delta)` `truncate()` 复位仅 `1.29 ms`）与 C 侧 4 KiB 分段 DDR4 搬运（`libfast_spec.so`）。
  - **Tile-15（`slot 1016`）硬件归约对齐**：彻底定位并零重编修复 `verify_b8` 与 `decode_s1` 的 DPICO 64-slot FP16 归约差异（Case 3 单 token 对比达 `h_cos=1.0000000, h_max=0.0000, tot_K=0/6144`），各深度精确率统一提升 **`+2 / 11`**（`d=4` 达 **`10 / 11` 逐 token 精确**；推荐 `T2` 达 **`9 / 11` 精确、`10 / 11` 语义参数精确、`11 / 11` 工具名全对**）。
  - **`camera11` 解码再提速（推荐 `T2_xtight_w2`）**：宏平均 **`25.00 tok/s`**（micro **`24.82`**、10 工具调用均值 **`26.18`**、峰值 **`32.26 tok/s`**、Case 5 闲聊 **`13.26 tok/s`**；仅 `3.16` 次 EAGLE 调用 / `19.7 ms` draft，NPU 占比 **97.0%**）。
  - **1K → 10K → 16K 封顶 → 17K 滑窗淘汰 → 复位回 1K 全生命周期验证（方案 A）**：双池全程钉住 Page 0 `<1K` 系统前缀且 `eagle_synced = True`：
    - `1K` `26.64 tok/s`（暖 TTFT `197.2 ms`）→ `4K` `14.07–16.36` → `8K` `8.36` → **`10K` 标配** **`7.47–14.15 tok/s`**（较无投机 `4.53` 提速 **`1.65×–3.12×`**）→ **`16K` 封顶** **`6.02 tok/s`** → **`17K` 淘汰后** **`5.71 tok/s`** → 复位回 `1K` **`180.8 ms` / `27.06 tok/s`**。

下载资产校验：`sha256sum -c --ignore-missing SHA256SUMS.camera-agent-paged`（从 `r2` 升级仅需更新 `65 KiB` 的 `camera-agent-paged-runtime.tar.gz`）。详见 [`docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md`](../../docs/CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md)。
