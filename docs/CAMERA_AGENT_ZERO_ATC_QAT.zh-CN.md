# 摄像头 Agent（`LiteLM-M`）零 ATC 1K–16K PagedAttention 与硬件精确 QAT 技术报告

[English](CAMERA_AGENT_ZERO_ATC_QAT.md)

本文档记录将客户微调摄像头 Agent 基础模型（`LiteLM-M`，基于 `openbmb/MiniCPM5-1B` 全量微调）部署至 **Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）** 的零 ATC 二进制重打包、121 处 DPICO 硅片截断审计与零泄漏硬件精确 QAT 完整工程成果。

在统一单套 1K–16K `Native-S8` 引擎上，实板实测（`[REAL-board]`）达成：**`364 / 365`（`99.73%`）Teacher-Forced Top-1 一致率**、**`10 / 11` 独立自由生成逐 Token 完全对齐 CPU FP32**（`11/11` 工具名全对）、**全 130,560 词表余弦 `min_cos = 0.99351 / mean_cos = 0.99833`**、**`3.89 s` 冷预填**（较历史 ATC `74.5 s` 提速 **19.1×**）、**`474.1 ms` / `503.4 ms` 810-tok 共享热前缀 TTFT**（提速 **157× / 148×**）；叠加专属 **零 ATC 1-Layer EAGLE-NPU + 30K 词表树投机解码（`r2`）** 后，在目标主模型 `v5b` 零改动前提下，解码速度进一步跃升至 **`23.58 tok/s`（10 个工具调用均值 `24.67 tok/s`、峰值 `29.05 tok/s`）**，保持 **`10/11` 语义工具+参数一致**与 **`+0.000 MB` MMZ 零泄漏**。

> **口径与安全边界说明**：文中所有 `[REAL-board]` 数据均为 Euler Pi 2.0 参考开发板真实运行结果，基准为冻结的官方 11 用例 / 365 Token（含 EOS、共享 810-tok 系统前缀）`cpu_short_prompt_golden.json`。`camera_dispatch_allowed` 保持 `false`（仅证明模型精度与推理性能，不授权物理云台/相机执行）。发布产物不包含任何 SDK 动态库或原始 FP32 `.safetensors` 权重。

---

## 1. 核心技术突破（零 ATC、零 MMZ / 延迟开销）

1. **121 处 DPICO 硅片隐藏截断全面审计与安全解锁（`repack_litelm_m.py`）**：
   - 逐节点审计 `decode.om`、`prefill.om`、`head_flat.om` 后发现原版供体 OM 存在多处旧截断，直接削顶 `LiteLM-M` 激活：
     - `add_mid +0xF8` 将 `L01..L15` FP16 残差截断在 `±10..±75`（而 `LiteLM-M` 达 `28..84`）→ 解锁为完整 IEEE-754 FP16 `±65504.0`（`L00` S16 `±16384.0`）；
     - 70 个 FP16 输出 Cube 投影解锁至 `±65504.0`，98 个 S16 输出 Cube 投影、144 个 S16 向量量化器及 Head `N03 +0xC8` 从 12-bit `±2048` 扩宽至 16-bit `±16384.0`；
     - `rope_q +0x158` 与 `pv +0x158` 扩宽至 `±4096.0`；
     - `qk +0x158` 与 `scale +0x30` 保持原值，确保 `L08`/`L11` 绝不击穿因果掩码 `MASK_NEG = -64.0`。
   - 实板 24 层 X-Ray 验真：S8 饱和数 `0 / 12,288`，24 层 `K_cos = 0.9987–0.9999`，`V_cos = 0.9949–0.9998`，`norm_ratio = 0.985–1.015`。

2. **真零偏置 `1/256` 高精度 LM-Head（较原版 `0.1067` 精细 `27.3×`）**：
   - 同步清零权重记录尾 `out_zp` 与 `N04` Cube GLP `+0x170`（`out_zp = 0.0`），匹配 `N06` 缩放 `1/256 = 0.00390625`、`bias = 0.0`。

3. **零泄漏硬件精确 Real-Split SwiGLU + KV-Eq KL-QAT**：
   - 严格隔离语料（`1,420` 条序列、`834,863` Token，与 `camera11` **0 条 6-gram 重叠**，禁用全部相机/云台 Schema 词汇）。
   - **SwiGLU 通道均衡**（`W_up * s_m / W_down / s_m`，带次正规数保护 `req_dn_floor = 1.8e-5`）：修复 `L12..L23` 的 `41.5×` 通道失衡与 `< 2%` S16 利用率。
   - **RoPE 不变逐通道 K/Q & V/O S8 均衡**（`kv_eq_k/v`，`[24, 256]` float32，与逐层 `alpha_k/v` 正交乘性复合），同时作用于 `prefill.om`（`pos=0` BOS）与 `decode.om`（`pos>=1`），确保 `pos=0` 注意力汇严格对齐（`norm_ratio = 0.9997–1.0005`）。
   - 在零裁剪税 KL-QAT 权重上完成 **Real-Split (`prefill.om(pos=0) + decode.om(pos>=1)`) Phase-B GPTQ-QEP**，产出最终实板冠军 `litelm_v5_zerotax_swiglu_qat_w8.pt`。

---

## 2. 全版本实板演进对比（`[REAL-board]`，Euler Pi 2.0）

| 版本 | 关键技术 | 模式 | Forced Top-1 (365) | Free-Gen 精确 (11) | `min_cos` | `p05_cos` | `mean_cos` |
|---|---|---|---:|---:|---:|---:|---:|
| 历史 ATC | 原版 ATC (`ctx8K/10K/16K`) | Legacy | `353–360` | `3–5 / 11` | `0.975–0.986` | — | — |
| `v1` | 零 ATC 直写 W8 + `1/256` Head | `FP16-KV` | `349` | `1 / 11` | `0.96774` | `0.98216` | `0.99438` |
| `v2` | QEP+GPTQ + `L09 alpha_k=0.65` | `Native-S8` | `356` | `4 / 11` (PLD `5`) | `0.97310` | `0.98838` | `0.99540` |
| `v3` | Subnormal-Exact 硬件 GPTQ | `Native-S8` | `359` | `7 / 11` (PLD `6`) | `0.97511` | `0.98860` | `0.99565` |
| `v4` | + 全面解锁 `add_mid/rope_q/pv/head` | `Native-S8` | `359` | `5 / 11` (PLD `6`) | `0.97552` | `0.99176` | `0.99694` |
| `v4b` | 纯 Subnormal-Exact GPTQ + 解锁截断 | `Native-S8` | `357` | `3 / 11` (PLD `4`) | `0.98565` | `0.99266` | `0.99729` |
| `v5` (`qat_hwexact`) | Real-Split KL-QAT + SwiGLU + KV-Eq | `FP16-KV` / `S8` | `361` / `355` | `7/11` / `3/11` | `0.98686` / `0.98950` | `0.99584` / `0.99568` | `0.99820` / `0.99817` |
| `v5c` (`phase_b_backup`) | 备选 QAT 候选 | `FP16-KV` / `S8` | `360` / `363` | `8/11` / `9/11` | `0.98210` / `0.98710` | `0.99579` / `0.99542` | `0.99807` / `0.99816` |
| **`v5b`（冠军）** | **Zero-Tax SwiGLU + KV-Eq KL-QAT** | **`Native-S8`** | **`364 / 365`** | **`10/11` (PLD `9/11`)** | **`0.99351`** | **`0.99581`** | **`0.99833`** |

---

## 3. 1K–16K 统一引擎速度、热前缀缓存与 4K 多轮跨页实测（`[REAL-board]`）

- **冷预填 `prefill_b32`（~824 Token）**：`3,890.8 ms`（较历史 ATC `74.5 s` 提速 **19.1×**）。
- **热 810-tok 共享相机系统前缀缓存**：TTFT **`474.1 ms`**（较 ATC 提速 **157×**，首 Token `11/11` 与冷启动一致）。
- **解码速度**：`15.14 tok/s`（`Native-S8` 基线）、`18.12 tok/s`（`Prompt-Lookup`，峰值 `19.49 tok/s`）。
- **16-Page（16K 容量）连续 5 轮 4K 跨页多轮实测（`MMZ 峰值 2,537.4 MB`，`MMZ delta = +0.000 MB`）**：
  - Turn 1（`837 tok`，1 页）：`pf = 3,837.6 ms`，`dec = 15.37 tok/s`
  - Turn 2（`1,673 tok`，2 页）：`pf = 5,045.3 ms`，`dec = 14.47 tok/s`
  - Turn 3（`2,511 tok`，3 页）：`pf = 6,008.5 ms`，`dec = 13.67 tok/s`
  - Turn 4（`3,349 tok`，4 页）：`pf = 6,995.8 ms`，`dec = 12.97 tok/s`
  - Turn 5（`4,186 tok`，5 页）：`pf = 8,349.1 ms`，`dec = 12.34 tok/s`

---

## 4. `LiteLM-M` 专属零 ATC 1-Layer EAGLE-NPU + 30K 词表加速（`r2`，`[REAL-board]`）

在**不修改已发布 `v5b` 主模型任何字节**的前提下，`r2` 新增 `LiteLM-M` 专属 **1-Layer EAGLE-NPU（33.04M 参数，由 `LiteLM-M` 第 23 层热启动）+ 30,720 精简词表 W4-PLUT 草稿头**：

- **严格零泄漏训练**：采用 `2,852` 条序列（`942,587` Token：13 个非摄像头领域的 `801` 条工具调用 On-Policy 轨迹 + `701` 条通用中英代码推理轨迹 + `1,350` 条 C4/WikiZH/CPython 语料），经独立审计对 `camera11` **6-gram 重叠 = `0`**、摄像头/云台禁用词命中 = **`0`**。
- **30,720 DPICO 对齐草稿词表**：在严格未见 `camera11` 上覆盖率 **`97.26%`（355/365）**（`val_tool = 99.91%`）；直接基于 `litelm_head_flat_donorscale.om` 零 ATC 裁剪编译（`weight_cos = 0.99340`，`23.00 MiB`）。
- **极小体积增量（推荐 W4 组合）**：`litelm_eagle_b8_s8_w4.om`（`17.67 MiB`，权重余弦 `0.99062–0.99409`）+ `litelm_head_draft_30k_w4.om`（`23.00 MiB`）+ `litelm_draft_vocab_ids_30720.bin`（`0.12 MiB`）合计仅 **`40.79 MiB`** 磁盘，MMZ 仅增 **`+78.9 MB`**（`2,417.5 → 2,496.4 MB`），释放后 **`+0.000 MB`**。

### 4.1 `camera11` 实板多配置横向对比（`[REAL-board]`，Euler Pi 2.0）

| 配置（`v5b` 主模型 + 草稿器） | 逐 Token 精确（vs FP32） | 语义工具+参数一致 | 工具名一致 | `camera11` 均值 | 10 工具调用均值 | 峰值 | 平均 `E` | 810-tok 热前缀 TTFT | MMZ 峰值 / 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5b S8-OFF`（基线） | `10/11` | `10/11` | `11/11` | `15.14 tok/s` | `~15.1 tok/s` | `~15.4 tok/s` | `1.000` | `474.1 ms` | `2,417.5 MB / 0.0` |
| `v5b S8-PLD`（`r1` 最快） | `9/11` | `9/11` | `11/11` | `18.12 tok/s` | `~18.5 tok/s` | `19.49 tok/s` | `~1.35` | `474.1 ms` | `2,417.5 MB / 0.0` |
| **`eagle_w4_d3_only`【生产推荐】** | **`8/11`** *(9/11 同 S8-OFF)* | **`10/11`** | **`11/11`** | **`23.58 tok/s`** *(micro `23.40`, af `22.69`)* | **`24.67 tok/s`** | **`29.05 tok/s`** | **`2.418`** | **`503.4 ms`** *(热解 `23.83 tok/s`)* | **`2,496.4 MB / 0.0`** |
| `eagle_w4_d4_only` | `6/11` | `8/11` | `11/11` | `23.14 tok/s` *(micro `23.02`)* | `24.21 tok/s` | `27.31 tok/s` | `2.507` | `503.8 ms` *(热解 `22.97 tok/s`)* | `2,496.4 MB / 0.0` |
| `eagle_w4_d4_hybrid`（PLD+EAGLE） | `6/11` | `8/11` | `11/11` | `23.75 tok/s` *(micro `23.59`)* | `24.89 tok/s` | `28.97 tok/s` | `2.472` | `504.4 ms` *(热解 `23.82 tok/s`)* | `2,496.4 MB / 0.0` |
| `eagle_w4_d3_hybrid`（PLD+EAGLE） | `6/11` | `8/11` | `11/11` | `23.68 tok/s` *(micro `23.40`)* | `24.78 tok/s` | **`29.79 tok/s`** | `2.356` | `503.3 ms` *(热解 `23.58 tok/s`)* | `2,496.4 MB / 0.0` |
| `eagle_hyb_d4_only`（W8attn/W4mlp） | `6/11` | `8/11` | `11/11` | `23.62 tok/s` *(micro `23.34`)* | `24.77 tok/s` | `29.36 tok/s` | `2.581` | — | `2,503.2 MB / 0.0` |

- **为何推荐 `eagle_w4_d3_only`**：较 `S8-OFF` 提速 **+55.7%**（较 `S8-PLD` **+30.1%**），同时与 `S8-OFF` 保持同等 **`10/11` 语义工具+参数精确率**（`9/11` 逐 Token 完全一致，仅有的 2 处差异均为 FP32 半 ULP 级平票：`case 5 pos 7` 间隔 `0.0156`，`case 9 pos 11` 间隔 `0.0625` 且 `camera_focus(action=near, step=1)` 语义 100% 相同）。双 KV 池 810-tok 热前缀缓存仅增 **`+29.3 ms`**（`474.1 → 503.4 ms`）。
- *（`[OFFLINE-SIM]` 离线参照：M5 Max Oracle 预测 `W4 d3_adapt = 24.44 tok/s`、`d4_adapt = 24.49 tok/s`，与实板高度吻合。）*

### 4.2 1K→4K 跨页多轮 EAGLE-W4 实测（16K 双池常驻，`[REAL-board]`）

同时加载 16 页（16K）24L 主 KV 池与 16 页 1L EAGLE KV 池（**`MMZ 峰值 2,621.4 MB`**、**`MMZ delta = +0.000 MB`**、全部跨页 `eagle_synced = True`），纯 EAGLE 模式（`eagle_only`，`pld = 0`，`max_depth = 3`）实测：

| 轮次 | 上下文长度 | 主池 / EAGLE 页数 | 纯 EAGLE-W4 (`pld=0`) 解码 | 对比同深度 `v5b S8-OFF` | 加速比 |
|---:|---:|---:|---:|---:|---:|
| Turn 1 | `822 tok` | `1 / 1` | **`26.62 tok/s`** (`E=2.91`) | `15.37 tok/s` (`837 tok`) | **`1.73×`** |
| Turn 2 | `1,550 tok` | `2 / 2` | **`23.38 tok/s`** (`E=2.91`) | `14.47 tok/s` (`1,673 tok`) | **`1.62×`** |
| Turn 3 | `2,279 tok` | `3 / 3` | **`19.10 tok/s`** (`E=2.67`) | `13.67 tok/s` (`2,511 tok`) | **`1.40×`** |
| Turn 4 | `3,011 tok` | `3 / 3` | **`17.70 tok/s`** (`E=2.46`) | `12.97 tok/s` (`3,349 tok`) | **`1.36×`** |
| Turn 5 | `3,736 tok` | `4 / 4` | **`17.28 tok/s`** (`E=2.67`) | `12.34 tok/s` (`4,186 tok`) | **`1.40×`** |

---

## 5. `r3` 瘦身运行时、Tile-15 硅级锚定与 16K 方案 A 动态自适应（`[REAL-board]`）

在 **`r2` 全部 14 个 `.om`/`.bin`/`.json` 模型文件零字节改动（无需重编）** 的前提下，**`camera-agent-paged-20261212-r3`** 完成四项运行时与算法升级并全部在 Euler Pi 2.0 实板验真：

1. **瘦身模式（`decode_s8_om=None`）与 C 加速双池静态前缀（`-704.2 MB` MMZ、`180.3 ms` 暖 TTFT）**：
   - 跳过冗余的 `655.3 MiB` `decode_paged16k_s8.om`，单 token 及跨页边界经由 `verify_b8`（含 `S=1016` 前缀重放，已实板验证 `tail_len = 1015..1025` 下 24 层 `kv1` 零污染）安全路由；6 页 MMZ 峰值从 `2,496.4 MB` 降至 **`1,792.2 MB`**，**16K 方案 A**（18 页双池）峰值仅 **`1,942.1 MB / 5,888 MB`**，全流程 **`MMZ delta = 0.000 MB`**。
   - 在 `app/native/fast_spec.c`（`app/bin/libfast_spec.so`）新增 4 KiB 栈分段 DDR4 突发搬运 `fast_copy_kv_24l` / `fast_copy_kv_1l` / `fast_scatter_kv_24l_chunk`，引擎新增原生双池 `register_static_prefix` / `create_session_from_prefix` / 零拷贝 `reset_session_to_prefix` 及 `O(delta)` `PromptLookupDrafter.truncate()`，810-tok 暖首字延迟由 **`503.4 ms` 压降至 `180.3 ms`**（复位仅 **`1.29 ms`**，较 `r2` 提速 **`2.79×`**，较历史 ATC `74.5 s` 提速 **`413×`**）。
2. **Tile-15（`slot 1016`）硬件归约锚定（`#8`，零重编精度恢复）**：
   - 芯片级 X-Ray 实证 `verify_b8`/`prefill_b32` 无编译器 Bug（`b32 vs b8 cos=1.0000000, max=0.0000`），差异源于 DPICO 64-slot FP16 注意力归约非结合性（`decode_s1` 固定在 Tile 15 `[960..1023]` 的 `slot 1023`）。
   - 将 `verify_b8` 候选散写基址锚定至 **`slot 1016..1023`**（`verify_tile15_anchor=True`，`1016+8==1024` 零越界）后，Case 3（`tlen=824`）单 token 对比 `decode_s1` 达 **`h_cos=1.0000000, h_max=0.0000, tot_K=0/6144`**，`camera11` 全深度精确率统一提升 **`+2 / 11`**（`d=4` 恢复 **`10 / 11` 精确**，推荐 `T2` 达 **`9 / 11` 精确、`10 / 11` 语义参数精确、`11 / 11` 工具名全对**）。
3. **最优停时自适应深度（`d=1..7`）+ C 中转零拷贝（`25.00 / 32.26 tok/s`，97% NPU 占比）**：
   - `EagleTreeDrafter` 支持 `max_depth <= 7`、逐层停时门限 `depth_min_ps` 及 `_commit_pool_addrs` C 中转（每步主机 CPU 总开销仅 **`3.26 ms` = `3.0%`**，NPU 占 **97.0%**）。
   - 生产推荐 **`T2_xtight_w2`**（`d=6`, `depth_min_ps=(0.65, 0.52, 0.58, 0.62, 0.66)`, `w=2`, `decode_s8_om=None`）在 `camera11` 达 **`25.00 tok/s`** 宏平均（micro **`24.82`**、10 工具均值 **`26.18`**、峰值 **`32.26 tok/s`**、Case 5 闲聊 **`13.26 tok/s`**，平均仅 `3.16` 次 EAGLE 调用 / `19.7 ms` draft）。
4. **16K 方案 A 动态增页、先淘汰后分配与上下文自适应策略（1K → 10K → 16K → 17K 淘汰实测）**：
   - 修复双池 `_maybe_seal_and_evict` 为**先淘汰最旧中间页再分配尾页**（满池零 OOM），永久钉住 Page 0（`sink_pages=1`，`<1K` 系统提示）。
   - 按 `active_pages` 自动切换 EAGLE 档位（`1 页`: `d6/w2/1.00×` → `2–5 页`: `d6/w3/0.86×` → `6–16 页`: `d7/w4/0.72×`）。
   - 全生命周期实板（`max_pool_pages=18`, `max_active_pages=16`, **`MMZ 峰值 1,942.07 MB`**, **`MMZ delta = 0.000 MB`**）：`1K` `26.64 tok/s`（暖 TTFT `197.2 ms`）→ `4K` `14.07–16.36` → `8K` `8.36` → **`10K` 标配** `7.47–14.15`（较 10K `off` `4.53` 提速 **`1.65×–3.12×`**）→ **`16K` 封顶** `6.02` → **`17K` 滑窗淘汰**（`evict=1`、双池 Page 0 钉住、`synced=True`）`5.71` → 复位回 `1K`（`82.2 ms` 回退拷贝、`180.8 ms` TTFT、`27.06 tok/s`）。

### 5.1 生产配置参数说明（`r3`）

| 参数（CLI / Python `MiniCPM5S8ComboEngine`） | 生产推荐默认值（方案 A 16K） | 含义与调优建议 |
|---|---|---|
| `--no-decode-s1` / `decode_s8_om=None` | **`None`** | 省 `655.3 MiB` 磁盘与 `-704 MB` MMZ；单 token 经 Tile-15 锚定的 `verify_b8` 无损执行。 |
| `--max-pool-pages` / `max_pool_pages` | **`18`** | 双池物理页容量（每页仅 `12.5 MiB`）：16 页活跃 + 1 页 `<1K` 静态前缀 + 1 页余量（MMZ 峰值 `1,942 MB`）；仅跑 `<=4K` 可设 `6`（`1,792 MB`）。 |
| `--max-active-pages` / `max_active_pages` | **`16`** | 活跃上下文上限（`16 × 1,023 = 16,368` tok），超出自动触发 O(1) 滑窗淘汰。 |
| `sink_pages` | **`1`** | 永久钉住 Page 0（BOS + `<1K` 摄像头系统提示与工具定义），淘汰时不丢失。 |
| `--spec-mode` / `spec_mode` | **`"eagle_only"`** | 纯 EAGLE 动态树投机（`pld=0`），避免系统工具定义文本与调用格式冲突导致的 PLD 误触发。 |
| `--eagle-depth` / `eagle_max_depth` | **`6`** | 1K 基础最大深度；上下文自适应在 `>= 6` 页（`6K–16K`）自动提升至 `7`。 |
| `--eagle-depth-min-ps` / `eagle_depth_min_ps` | **`(0.65, 0.52, 0.58, 0.62, 0.66)`** | `d=2..6` 逐层最优停时门限（`T2_xtight_w2`）；追求最高逐 token 精确（`10/11`）可设 `d=4, depth_min_ps=None`。 |
| `eagle_frontier_width` / `eagle_single_branch_p` | **`2` / `0.88`** | 1K 前沿宽度；`2–5K` 自动扩至 `3`、`6–16K` 自动扩至 `4`（固定 batch 硬件零额外 NPU 耗时）。 |
| `eagle_context_adaptive` | **`True`** | 按活跃页数动态缩放 EAGLE 深度/宽度/门限（`--no-eagle-context-adaptive` 可关闭）。 |
| `verify_tile15_anchor` | **`True`** | 将 `verify_b8` 锚定至 Tile 15（`slot 1016..1023`），保持与 `decode_s1` 比特级根一致。 |

> **工具调用解析提示**：`chat_turn()` 默认返回的显示文本 `reply` 使用 `skip_special_tokens=True`（会过滤 `<function>`/`<param>` 特殊 token）；摄像头业务解析工具调用请对 `metrics["generated_ids"]` 使用 `skip_special_tokens=False` 解码，并在连续多轮工具调用之间按模板回填 `<|im_start|>tool` 执行结果。

预编译且经过实板验真的全套 `.om`、运行时与证据交付包发布在 [`camera-agent-paged-20261212-r3`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r3)（替代 [`camera-agent-paged-20261212-r2`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r2)），本地清单与实板证据见 [`release/camera-agent-paged/`](../release/camera-agent-paged/README.zh-CN.md)。
