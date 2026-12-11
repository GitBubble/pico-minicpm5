# 1-Layer EAGLE-NPU Training & 30K Draft Vocabulary Pipeline

[中文](README.zh-CN.md)

Reproducible PyTorch (Apple Silicon MPS / CUDA / CPU) training and zero-leakage
evaluation pipeline for the **33.04M-parameter 1-Layer EAGLE-3 Drafter**
(`Eagle1LayerDrafter`), whose architecture maps 1:1 to MiniCPM5-1B's Layer 23
and DPICO `DONOR_N24_OM` geometry (`H=1536`, `I=4608`, `16Q/2KV`, `D=128`,
`rope_theta=5e6`, standard `+1.0` residual).

## Files

- `fast_minicpm5.py`: Pure-PyTorch MiniCPM5-1B BF16 inference engine exposing
  pre-final-norm Layer-23 hidden states (`h_i`).
- `eagle_model.py`: `Eagle1LayerDrafter` (`33,036,288` params) with:
  - Scale-invariant dual linear fusion (`fc_h(unit_rmsnorm(h)*norm_h) + fc_e(unit_rmsnorm(e)*norm_e)`)
  - Parallel `K=4` Training-Time Test (`forward_ttt`) verified `< 1.2e-6`
    against sequential KV-cache rollout (`run_ttt_equivalence_unit_test`)
  - Per-head S8 KV fake-quantization (`fake_quant_s8_per_head`) matching
    SS928V100 silicon.
- `extract_eagle_data.py`: Extracts contiguous sequence-level on-policy greedy
  rollouts (including two-turn dialogues) + teacher-forced EN/ZH/Python chunks
  with strict 6-gram holdout deduplication (`0` overlaps against all 11
  held-out prompts).
- `build_draft_vocab.py`: Constructs the hardware-aligned `V_draft = 30,720`
  (`192 × 160 = 30 × 1024`) draft vocabulary strictly from training-split
  MiniCPM5 expected probabilities + filtered corpora (`97.58%` `val_onpol`,
  `95.74%` 11-prompt held-out coverage).
- `train_eagle_mps.py`: Warm-starts from MiniCPM5 Layer 23 and trains with
  exact 30,720-vocab `Analytic30KDistill` (`0.75 KL + 0.25 CE` in-vocab,
  `1.0 KL` OOV), step weights `[1.0, 0.85, 0.70, 0.55]` over `K=4` TTT steps,
  post-final-norm feature anchor, and RMS norm anchor (`||h_out|| p50 = 60.14`).
- `eval_eagle_oracle.py`: Offline 11-prompt held-out oracle benchmark comparing
  FP16 vs W4-PLUT + S8 KV quantized EAGLE tree acceptance.
- `medusa_model.py`: Phase-4 Medusa-5 V1/V2 architecture (kept for ablation).

## Usage

```bash
export MINICPM5_MODEL_DIR=/path/to/openbmb-MiniCPM5-1B
export PICO_CALIB_CORPUS_DIR=/path/to/calib_corpus
export PICO_EAGLE_WORK_DIR=work/eagle

python3 experimental/eagle_train/eagle_model.py          # Gate-0 TTT equivalence unit test
python3 experimental/eagle_train/extract_eagle_data.py   # Extract 732K-token zero-leakage sequences
python3 experimental/eagle_train/build_draft_vocab.py    # Build 30,720-token draft vocab
python3 experimental/eagle_train/train_eagle_mps.py      # Train Eagle1LayerDrafter (~45 min on M5 Max)
python3 experimental/eagle_train/eval_eagle_oracle.py    # 11-prompt held-out offline oracle
```

The trained checkpoint (`eagle1l_minicpm5.pt`, 63.0 MiB) is distributed via the
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
pre-release.
