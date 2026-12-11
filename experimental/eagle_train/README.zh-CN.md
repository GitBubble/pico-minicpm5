# 1-Layer EAGLE-NPU 训练与 30K 草稿词表流水线

[English](README.md)

面向 **3,304 万参数 1-Layer EAGLE-3 草稿模型（`Eagle1LayerDrafter`）** 的可复现
PyTorch（Apple Silicon MPS / CUDA / CPU）训练与零泄漏评测流水线。模型结构与
MiniCPM5-1B Layer 23 及 DPICO `DONOR_N24_OM` 1:1 对齐（`H=1536`、`I=4608`、
`16Q/2KV`、`D=128`、`rope_theta=5e6`、标准 `+1.0` 残差）。

## 文件说明

- `fast_minicpm5.py`：纯 PyTorch MiniCPM5-1B BF16 推理引擎，暴露 `model.norm` 之前的
  Layer-23 隐状态（`h_i`）。
- `eagle_model.py`：`Eagle1LayerDrafter`（`33,036,288` 参数），包含尺度不变双路线性融合、
  与顺序 KV 推理数值误差 `< 1.2e-6` 的并行 `K=4` TTT 前向（含单元测试
  `run_ttt_equivalence_unit_test`）以及逐头 S8 KV 伪量化。
- `extract_eagle_data.py`：提取连续序列级 on-policy 贪心轨迹（含两轮对话）与中英代码
  teacher-forced 片段，严格 6-gram 留出集去重（与 11 题留出集重叠为 `0`）。
- `build_draft_vocab.py`：仅基于训练集期望概率分布与过滤语料构建硬件严格对齐的
  `V_draft = 30,720`（`192 × 160 = 30 × 1024`）草稿词表（`val_onpol` 覆盖 `97.58%`，
  11 题留出集覆盖 `95.74%`）。
- `train_eagle_mps.py`：从 MiniCPM5 Layer 23 热启动，使用精确 30,720 词表解析梯度蒸馏
  （`Analytic30KDistill`：`0.75 KL + 0.25 CE` 词表内 / `1.0 KL` 词表外）、`K=4` 步权
  `[1.0, 0.85, 0.70, 0.55]` 与隐状态范数锚定（`||h_out|| p50 = 60.14`）。
- `eval_eagle_oracle.py`：11 题留出集离线 Oracle 评估脚本（对比 FP16 与 W4-PLUT + S8 KV）。
- `medusa_model.py`：Phase-4 Medusa-5 V1/V2 结构（保留用于消融对比）。

训练权重 `eagle1l_minicpm5.pt`（63.0 MiB）随预发布版本
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
发布。
