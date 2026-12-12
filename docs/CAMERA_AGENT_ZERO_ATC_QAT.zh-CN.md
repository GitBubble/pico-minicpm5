# 摄像头 Agent（`LiteLM-M`）零 ATC 1K–16K PagedAttention 与硬件精确 QAT 技术报告

[English](CAMERA_AGENT_ZERO_ATC_QAT.md)

本文档记录将客户微调摄像头 Agent 基础模型（`LiteLM-M`，基于 `openbmb/MiniCPM5-1B` 全量微调）部署至 **Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`）** 的零 ATC 二进制重打包、121 处 DPICO 硅片截断审计与零泄漏硬件精确 QAT 完整工程成果。

在统一单套 1K–16K `Native-S8` 引擎上，实板实测（`[REAL-board]`）达成：**`364 / 365`（`99.73%`）Teacher-Forced Top-1 一致率**、**`10 / 11` 独立自由生成逐 Token 完全对齐 CPU FP32**（`11/11` 工具名全对）、**全 130,560 词表余弦 `min_cos = 0.99351 / mean_cos = 0.99833`**、**`3.89 s` 冷预填**（较历史 ATC `74.5 s` 提速 **19.1×**）、**`474.1 ms` 810-tok 共享热前缀 TTFT**（提速 **157×**）、**`15.14–18.12 tok/s`** 解码吞吐与 **`+0.000 MB` MMZ 零泄漏**。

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

预编译且经过实板验真的 `.om` 交付包与校验和发布在 [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1)，本地清单与实板证据见 [`release/camera-agent-paged/`](../release/camera-agent-paged/README.zh-CN.md)。
