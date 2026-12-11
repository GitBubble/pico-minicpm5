# Hi3403 / SS928V100 原生 S8 PagedAttention、B32 预填充与零 ATC 1-Layer EAGLE-NPU

[English](PAGED_ATTENTION_AND_EAGLE_NPU.md)

本文记录在 **Euler Pi 2.0（Hi3403 / SS928V100，`SS928V100_SDK_V2.0.2.2`，5.88 GB MMZ）**
上，将 MiniCPM5-1B 从静态窗口单 token 推理（`ctx1024 9.96 tok/s`，S1 预填充 `79.5 ms/tok`）
升级为动态分页长上下文与 NPU 原生投机解码的完整技术方案与板端实测数据：

- **Native-S8 PagedAttention（4K–16K+ 活跃上下文、32K 物理页池）**：支持分层 SHA-256
  自动前缀缓存、页内多轮零重算续接与保留 Attention Sink 的滑动窗口淘汰；
- **Batch-32 原生预填充（`prefill_b32_paged16k_s8.om`）**：**1K 达 `266.5 tok/s`**、
  **4K 达 `119.2 tok/s`**（相比 S1 逐词预填充提速 **`12.7×–21.2×`**，512-token prompt 从
  ~`41 s` 降至 `~1.9 s`）；
- **无损 Prompt-Lookup 投机解码（`pld`）**：1K RAG / 代码编辑达 **`75.7 tok/s`**、
  4K 长文 RAG 达 **`37.5 tok/s`**（`100%` W8 比特级无损，零额外 MMZ）；
- **零 ATC 1-Layer EAGLE-NPU + 30K 裁剪词表 W4-PLUT 草稿头 + 独立 Cortex-A55 C 加速器
  （`libfast_spec.so`）**：**代码均速 `22.56 tok/s`**（`code_lru 23.41`、`code_sort_zh 21.72`）、
  **推理均速 `20.05 tok/s`**、**11 题严格留出集均速 `17.63 tok/s`**、**4K 长文大海捞针
  `15.10 tok/s`（EMA）**、**多轮 Turn-2 续写 `17.62 tok/s`（TTFT `372.6 ms`）**。

除特别标注 **`[OFFLINE-ORACLE]`** 外，下文所有指标均为 Euler Pi 2.0 实板实测
**`[REAL-board]`**，全部测试结束后释放显存 **`MMZ delta = +0.00 MB`**。原始 JSON 证据见
[`release/paged-eagle/`](../release/paged-eagle/README.zh-CN.md)。

---

## 1. 整体架构

不同于为每档长度编译静态 `decode.ctx{4096,8192,16384}.om`（静态 workspace 高达
`411.7 MiB`，且每步必须全量扫完固定窗口），所有计算共享同一片动态
**Native-S8 Paged KV 物理页池**（每页 `1,023` token，24 层仅 `11.99 MiB/页`，`32` 页
`32,736` token 总计仅 `383.8 MiB` MMZ）：

```text
用户 Prompt / 多轮历史
  │ 分层 SHA-256 页哈希命中（前缀零重算）
  ▼
prefill_b32_paged16k_s8.om（B=32，1K 266.5 tok/s，4K 119.2 tok/s）
  + verify_b8_paged16k_s8.om（B=8 尾部与短 Turn-2 预填充）
  │ 直接写入共享 Native-S8 PagedKVPoolS8
  ▼
投机草稿阶段（每步自适应选择）：
  ├─ PromptLookupDrafter（O(1) 多阶 n=5..2 匹配，<0.05 ms CPU，0 MB MMZ）
  └─ 1-Layer EAGLE-NPU（eagle_b8_s8_{w4,hybrid,w8}.om，33.04M 参数，原生 S8 KV）
       + head_draft_30k_w4.om（30,720 裁剪词表 W4-PLUT，2.21 ms NPU）
       + libfast_spec.so（独立 Cortex-A55 无 libc C 加速器，16.5 KB）
  ▼
精确 W8 并行验证（100% 目标模型无损分布）：
  verify_b8_paged16k_s8.om（1K 72.2 ms / 4K 113.6 ms）
  + head_flat_b8.om（W8 精确 130,560 词表 argmax，14.55 ms NPU + ~1.6 ms C）
  └─ 无匹配/低接受率时无缝回落至 decode_paged16k_s8.om（B=1，1K 56.1 ms / 4K 69.0 ms）
```

---

## 2. 零 ATC PICO ISA 二进制编译

所有新 `.om` 均由 [`experimental/zero_atc_compiler/`](../experimental/zero_atc_compiler/README.zh-CN.md)
基于已过门 donor OM（`decode.om`、`head_flat.om`、`layer0_ctx256.om`）在数秒内直接编译生成，
**全程无需调用 ATC**，并严格满足全部 DPICO V100/V101 实硅硬件约束（`pico_isa.py`）：

1. 所有非分支 64 位指令字必须满足**偶校验**（`bit63 = popcount(w[62:0]) & 1`）。
2. 条件分支（`jc` `0x25`、`jnc` `0x26`）必须 `bit63 = 1`；无条件跳转 `jmp`（`0x24`）必须 `bit63 = 0`。
3. 指令流总字数必须为偶数（16 字节对齐）。
4. Euler Pi 物理 MMZ 地址跨越 4 GiB 边界（`0xD0000000..0x23FFFFFFF`），全部页表寻址均带显式无符号进位累加至 `spr19`。
5. `param_head` 16 字节对齐，Item-TLV 流偏移、`tmp_buf_size` 与 EOF 页脚同步重算。

### 模型清单与板端实硅精度（`[REAL-board]`）

| 模型文件 | 体积 | NPU 耗时（`1K` / `4K` / `16K`） | 板端数值一致性 | 作用 |
|---|---:|---|---|---|
| `decode_paged16k_s8.om` | 655.3 MiB | `56.1 / 69.0 / 119.9 ms` | S8 分页精确 | B=1 Native-S8 分页解码 |
| `verify_b8_paged16k_s8.om` | 656.6 MiB | `72.2 / 113.6 / — ms` | 100% W8 无损 | B=8 投机树验证与短预填充 |
| `prefill_b32_paged16k_s8.om` | 657.1 MiB | `266.5 / 119.2 / 37.7 tok/s` | 8K 大海捞针精确命中 | B=32 原生分页预填充 |
| `head_flat_b8.om` | 193.3 MiB | `14.55 ms`（`k=1..8` 一次算完） | 100% W8 精确 | Batch-8 验证词表头 + 128 块 Q8 最大值头 |
| `head_draft_30k_w4.om` | 23.0 MiB | `2.21 ms`（比 130K 快 4.3×） | `w_cos=0.99338`，30/30 块精确 | 30,720 裁剪词表 W4-PLUT 草稿头 |
| `eagle_b8_s8_w4.om` | 17.7 MiB | `2.84 / 4.56 ms` | `cos = 0.969–0.973` | 1-Layer EAGLE-NPU 草稿器（默认最快） |
| `eagle_b8_s8_hybrid.om` | 24.4 MiB | `3.24 / 4.96 ms` | `cos = 0.989–0.991` | 1-Layer EAGLE-NPU（W8 注意力 + W4 MLP） |
| `eagle_b8_s8_w8.om` | 34.5 MiB | `3.83 / 5.60 ms` | `cos = 0.9985–0.9988` | 1-Layer EAGLE-NPU（全 W8 精度） |

全套 Phase-3 + Phase-5 模型及 32K S8 页池常驻总 MMZ 仅 **`2,621.4 MB / 5,888 MB`**
（相比纯 `off` 基线仅增加 `+84 MB`，释放后 `MMZ delta = +0.00 MB`）。

---

## 3. 1-Layer EAGLE-NPU 与 30K 裁剪词表

- **模型结构（`experimental/eagle_train/eagle_model.py`）**：`Eagle1LayerDrafter` 共
  `33,036,288` 参数（相比 Phase-4 的 106.2M `DualStreamMedusa5` 缩小 **`3.2×`**），与
  MiniCPM5-1B Layer 23 1:1 对齐；自带独立 Native-S8 `EaglePagedKVPoolS8`（每 1,023-token
  页仅 `0.52 MiB`，支持 +1 偏移对齐的 SHA-256 前缀缓存）。
- **硬件对齐 30,720 草稿词表（`draft_vocab_coverage.json`）**：`30,720 = 192 × 160 = 120 × 256
  = 30 × 1024`，严格仅由训练集期望概率分布与过滤语料构建（与验证集及 11 条留出提示词零重叠），
  `val_onpol` 覆盖 **`97.58%`**，11 题留出集覆盖 **`95.74%`**（中文 `98.54%`、推理 `98.12%`）。
- **零泄漏序列级 TTT 训练**：在 732,154 连续 token（2,778 条序列，与 11 题留出集 6-gram 重叠为
  `0`）上热启动训练；并行 `K=4` TTT 与顺序 KV 展开数值差 `< 1.2e-6`；`val_onpol` 相对全 130,560
  词表真值 Top-1/Top-2：`k0 = 51.52% / 62.48%`、`k1 = 44.41% / 55.52%`、`k2 = 43.08% / 53.34%`、
  `k3 = 42.57% / 52.59%`。

---

## 4. 独立无依赖 Cortex-A55 C 加速器（`app/native/fast_spec.c`）

在 Euler Pi 的四核 Cortex-A55 上，纯 Python 处理 130K/30K logits、RoPE、Mask 与 S8 KV
散写每步消耗约 30 ms。`app/native/fast_spec.c` 编译为 **16.5 KB 零 libc、零 SDK 依赖的
AArch64 共享库**（`app/bin/libfast_spec.so`，`SHA-256: 5ea0c7d9...`）：

- `head_flat_b8` 整步压至 **`16.2 ms`**（`14.55 ms` NPU + `~1.6 ms` C 后处理，零 ioctl 开销）。
- 3 步 W4 EAGLE + 30K Head 草稿总耗时从初版 Python 的 `50.5 ms` 降至 **`17.8–19.8 ms`**（提速 `2.7×`）。
- 缺失 `.so` 时 `app/src/paged/fast_spec_loader.py` 自动无感回退至纯 Python 实现。

---

## 5. 板端端到端实测结果（`[REAL-board]`）

### A. Phase-3 Native-S8 分页 + B32 预填充 + Prompt-Lookup（`phase3_combo_results.json`）

| 场景 | S8 基线 `off` | Prompt-Lookup (`adaptive`) | 加速比 | 一致性 | 备注 |
|---|---:|---:|---:|---|---|
| 1K RAG 抽取 | `14.31 tok/s` | **`75.68 tok/s`** | `5.29×` | `110/110` | W8 比特级无损 |
| 1K 代码编辑 (`code_edit`) | `14.31 tok/s` | **`75.71 tok/s`** | `5.29×` | `110/110` | W8 比特级无损 |
| 4K 长文档 RAG | `11.77 tok/s` | **`37.46 tok/s`** | `3.18×` | `110/110` | 前缀缓存 TTFT `28.7 s → 8.99 s` |
| 4K 多轮续写 T2 / T3 | `11.77 tok/s` | **`27.06 tok/s`** (T3) | `2.30×` | Exact | Turn-2 TTFT **`639.8 ms`** |
| 开放闲聊（无匹配） | `13.96 tok/s` | `14.00 tok/s` | `1.00×` | `64/64` | 零负优化 |

### B. Phase-5 1-Layer EAGLE-NPU 11 题严格留出 + 4K + 多轮实测（`phase5_eagle_final_results.json`）

默认配置：`eagle_w4_d3_adapt`（`eagle_b8_s8_w4.om` + `head_draft_30k_w4.om` + `libfast_spec.so`，`max_depth=3`，W8 精确校验）。

| 类别 / 场景 | `v0.2.1` S1 | Paged-S8 `off` | Phase-4 Medusa V2b | **Phase-5 EAGLE-NPU** | 对比 `off` / `v0.2.1` |
|---|---:|---:|---:|---:|---:|
| **代码均值**（`code_lru`, `code_sort_zh`） | `9.96` | `14.27` | `21.67`（`code_lru`） | **`22.56 tok/s`**（`23.41` / `21.72`） | `1.58×` / `2.27×` |
| **数学推理均值**（`math_pool_zh`, `math_train_en`） | `9.96` | `14.28` | `16.41`（`math_train`） | **`20.05 tok/s`**（`20.67` / `19.42`） | `1.40×` / `2.01×` |
| **英文闲聊均值**（4 题） | `9.96` | `14.26` | `14.92`（2 题） | **`15.77 tok/s`**（`14.76–17.15`） | `1.11×` / `1.58×` |
| **中文闲聊均值**（3 题） | `9.96` | `14.27` | `13.17`（2 题） | **`15.22 tok/s`**（W8 `zh_db 17.72`） | `1.07×` / `1.53×` |
| **11 题严格留出总均值** | `9.96` | `14.27` | — | **`17.63 tok/s`** | `1.24×` / `1.77×` |
| **Phase-4 同 6 题均值** | `9.96` | `14.27` | `15.71` | **`17.30 tok/s`**（`+1.59`） | `1.21×` / `1.74×` |
| **4K 长文大海捞针（5,254 tok，6 页）** | `7.81` | `11.01` | `15.18`（`15.61` EMA） | **`12.99` / `15.10 tok/s`（EMA）** | `1.37×` / `1.93×`（精确命中 `QUARTZ-8419`） |
| **多轮 Turn-2 前缀缓存命中** | — | — | — | **`17.62 tok/s`**，TTFT `372.6 ms` | `eagle_synced = True` |

注：`code_lru` 在 112 token 长度下实测达 `24.81 tok/s`（`[REAL-board]`）。离线 11 题
Oracle 评估（`[OFFLINE-ORACLE]`）单独保存在
[`release/paged-eagle/eagle1l_oracle_eval.json`](../release/paged-eagle/eagle1l_oracle_eval.json)。

---

## 6. Euler Pi 2.0 部署方式

在已有基础部署目录（含 `models/prefill.om`、`assets/token_embedding.f16.bin`、
`assets/tokenizer.json` 与 `app/lib/`）中，从预发布版本
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
下载分页与 EAGLE 模型包：

```bash
mkdir -p models/paged
gh release download paged-eagle-20261211-r1 --repo GitBubble/pico-minicpm5 \
  --dir models/paged \
  --pattern 'decode_paged16k_s8.om' \
  --pattern 'verify_b8_paged16k_s8.om' \
  --pattern 'prefill_b32_paged16k_s8.om' \
  --pattern 'head_flat_b8.om' \
  --pattern 'eagle_b8_s8_w4.om' \
  --pattern 'head_draft_30k_w4.om' \
  --pattern 'draft_vocab_ids_30720.bin' \
  --pattern 'kv_s8_scales.json' \
  --pattern 'SHA256SUMS.paged-eagle'

(cd models/paged && sha256sum -c --ignore-missing SHA256SUMS.paged-eagle)

# 启动交互式多轮对话（默认 Native-S8 Paged + B32 预填充 + 1-Layer EAGLE-NPU）
./app/paged_chat.sh --chat

# 单轮测试（可切换 --spec-mode adaptive 启用零显存 PLD，或 --eagle-variant w8）
./app/paged_chat.sh --prompt '用 Python 实现一个 LRU 缓存类。' --max-new-tokens 128
```
