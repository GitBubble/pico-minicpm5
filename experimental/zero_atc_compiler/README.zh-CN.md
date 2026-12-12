# 零 ATC PICO ISA 二进制编译器

[English](README.md)

自包含的 DPICO V100/V101（Hi3403 / SS928V100）二进制指令流与参数表编译器，直接基于
已验收的 donor `.om` 在数秒内编译出 Native-S8 PagedAttention、B32 Prefill、Batch-8
词表头、30K W4-PLUT 草稿头与 1-Layer EAGLE-NPU 可执行模型——**全程无需调用 ATC**。

## 模块说明

- `om_format.py`、`om_container.py`：PICO `.om` 32 字节文件头、参数区、指令流与
  Item-TLV 解析与封装器。
- `pico_isa.py`：SS928V100 实硅验证的 64 位 ISA 汇编器与重定位器（非分支字偶校验、
  `jc`/`jnc` bit63=1、`jmp` bit63=0、指令总字数偶数对齐、跨 4 GiB 物理 MMZ 64 位进位
  加法、Item-TLV 修补）。
- `pico_a16w4_plut_packer.py`：严格 fail-closed 的 A16W4/u4i 16 项查找表（PLUT）权重
  编码器（tile32 半字节排布、每通道零点补偿、FP16 重标定）。
- `paged_attn_n1.py` / `paged_attn_n24.py` / `paged_prefill_b16_n24.py`：第一阶段 FP16
  Paged Online-Softmax 编译器。
- `paged_s8_n24.py`：生产级 24 层 Native-S8 PagedAttention 三件套：
  - `decode_paged16k_s8.om`（B=1，`1K=56.1 ms`，`4K=69.0 ms`）
  - `verify_b8_paged16k_s8.om`（B=8 投机树验证，`1K=72.2 ms`，`4K=113.6 ms`）
  - `prefill_b32_paged16k_s8.om`（B=32 原生预填充，`1K 266.5 tok/s`，`4K 119.2 tok/s`）
- `head_flat_b8.py`、`head_flat_b8_w4.py`：Batch-8 并行 130,560 词表头，内置 NPU 端
  128 块 Q8 块最大值归约头（W8 / W4-PLUT）。
- `head_draft_30k_w4.py`：严格对齐硬件的 `V_draft = 30,720`（`192 × 160`、`30 × 1024`）
  W4-PLUT 草稿词表头（`23.0 MiB`，`2.21 ms` NPU，权重 cosine `0.99338`）。
- `eagle_layer_n1_s8.py`、`eagle_ref_model.py`：1-Layer EAGLE-NPU S8-KV 编译器，生成
  `eagle_b8_s8_{w4,hybrid,w8}.om`（`17.7 / 24.4 / 34.5 MiB`，板端实测 cosine
  `0.973 / 0.991 / 0.9988`）。
- `medusa_heads_n24.py`：Phase-4 Medusa-5 V1/V2 编译器（保留用于消融复现）。
- `repack_litelm_m.py`、`score_board_logits.py`：面向微调版 MiniCPM5-1B（`LiteLM-M`）
  的零 ATC 权重/缩放/121 处截断解锁重打包编译器（真零偏置 `1/256` 头、逐通道 `kv_eq_k/v`
  与 `alpha_k/v` 对齐）及全 130,560 词表余弦评分器（实板 `364/365`，对应预发布
  [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1)）。

## 编译命令示例

```bash
export PICO_DONOR_N24_OM=/path/to/decode.om
export PICO_DONOR_HEAD_OM=/path/to/head_flat.om
export PICO_DONOR_N1_OM=/path/to/layer0_ctx256.om
export PICO_PAGED_OUT_DIR=models/paged
export MINICPM5_MODEL_DIR=/path/to/minicpm5-1b

PYTHONPATH=experimental python3 -m zero_atc_compiler.paged_s8_n24
PYTHONPATH=experimental python3 -m zero_atc_compiler.head_flat_b8
PYTHONPATH=experimental python3 -m zero_atc_compiler.head_draft_30k_w4 \
  --vocab-npy work/eagle/draft_vocab_ids_30720.npy --batch-b 4
PYTHONPATH=experimental python3 -m zero_atc_compiler.eagle_layer_n1_s8 \
  --ckpt work/eagle/eagle1l_minicpm5.pt --mode all
```

板端验收通过的预编译 `.om` 随预发布版本
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
及 `SHA256SUMS.paged-eagle` 一并分发。
