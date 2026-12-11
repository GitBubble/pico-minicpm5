# 实验性扩展

[English](README.md)

本目录存放默认 ONNX→ATC 三句柄主流水线之外的实验性扩展：

| 子目录 | 作用 | 状态 |
|---|---|---|
| [`zero_atc_compiler/`](zero_atc_compiler/README.zh-CN.md) | 零 ATC PICO ISA 二进制编译器：Native-S8 PagedAttention（`decode` / `verify_b8` / `prefill_b32`）、Batch-8 `head_flat`、30K 词表 W4-PLUT 草稿头与 1-Layer EAGLE-NPU（`w4`/`hybrid`/`w8`） | Euler Pi 2.0（Hi3403/SS928V100）板端实测通过 |
| [`eagle_train/`](eagle_train/README.zh-CN.md) | `Eagle1LayerDrafter` 的零泄漏 `30,720` 草稿词表构建、序列级数据提取、并行 `K=4` TTT MPS 训练与 11 题严格留出集离线评估 | 已验证（留出集词表覆盖 `95.74%`；板端均速 `17.63 tok/s`，代码 `22.56 tok/s`） |

## 关于 OM 二进制 post-link 的说明

将独立编译的单层 OM 直接拼接仍不属于默认三句柄流水线；已验收的默认版本是在
ONNX 图级串联 24 层再交给 ATC 编译。`zero_atc_compiler/` 则是基于已过门的
donor OM（`decode.om`、`head_flat.om`、`layer0_ctx256.om`），在 DPICO
指令流与参数表层完成原位编译、奇偶校验、分支重定位、Item-TLV 修补，并通过了
板端逐层 cosine 与端到端验收。详见
[`docs/PAGED_ATTENTION_AND_EAGLE_NPU.zh-CN.md`](../docs/PAGED_ATTENTION_AND_EAGLE_NPU.zh-CN.md)。
