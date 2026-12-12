# Zero-ATC PICO ISA Compilers

[中文](README.zh-CN.md)

Self-contained DPICO V100/V101 (Hi3403 / SS928V100) binary instruction-stream
and parameter-table compilers that transform qualified donor `.om` models into
PagedAttention, B32 Prefill, Batch-8 LM Head, 30K W4-PLUT Draft Head, and
1-Layer EAGLE-NPU executables in seconds — with **no ATC invocation**.

## Components

- `om_format.py` & `om_container.py`: PICO `.om` 32-byte header / param /
  instruction / Item-TLV parser and container packer.
- `pico_isa.py`: SS928V100-verified 64-bit ISA encoder, parity enforcement
  (non-branch even parity, `jc`/`jnc` bit63=1, `jmp` bit63=0, even word count),
  64-bit MMZ carry-addition helper (for physical addresses crossing 4 GiB),
  branch relocator, and Item-TLV patcher.
- `pico_a16w4_plut_packer.py`: Typed, fail-closed A16W4/u4i 16-entry PLUT
  weight codec (tile32 nibble layout + per-channel compensation + FP16 requant
  rescaling).
- `paged_attn_n1.py` / `paged_attn_n24.py` / `paged_prefill_b16_n24.py`:
  Tier-1 FP16 Paged Online-Softmax (`decode_paged16k.om`, `prefill_b16_paged16k.om`).
- `paged_s8_n24.py`: Production 24-layer Native-S8 PagedAttention suite:
  - `decode_paged16k_s8.om` (B=1, `1K=56.1 ms`, `4K=69.0 ms`)
  - `verify_b8_paged16k_s8.om` (B=8 tree/speculative verifier, `1K=72.2 ms`, `4K=113.6 ms`)
  - `prefill_b32_paged16k_s8.om` (B=32 native prefill, `266.5 tok/s @ 1K`, `119.2 tok/s @ 4K`)
- `head_flat_b8.py` & `head_flat_b8_w4.py`: Batch-8 parallel 130,560-vocab LM
  head with on-NPU 128-block Q8 max-reduction header (`head_flat_b8.om` W8,
  `head_flat_b8_w4.om` W4-PLUT).
- `head_draft_30k_w4.py`: Hardware-aligned `V_draft = 30,720` (`192 × 160`,
  `30 × 1024`) W4-PLUT draft head (`23.0 MiB`, `2.21 ms` NPU, `w_cos = 0.99338`).
- `eagle_layer_n1_s8.py` & `eagle_ref_model.py`: 1-Layer EAGLE-NPU S8-KV
  drafter compiler producing `eagle_b8_s8_{w4,hybrid,w8}.om`
  (`17.7 / 24.4 / 34.5 MiB`, board cosine `0.973 / 0.991 / 0.9988`).
- `medusa_heads_n24.py`: Phase-4 Medusa-5 V1/V2 compiler (kept for ablation
  reproducibility).
- `repack_litelm_m.py` & `score_board_logits.py`: Zero-ATC fine-tuned
  MiniCPM5-1B (`LiteLM-M`) weight/scale/clamp repacker (`121` silicon clamp
  unlocks, true zero-bias `1/256` head, per-channel `kv_eq_k/v` + `alpha_k/v`
  parity) and 130,560-vocab S16 logit cosine scorer (`364/365` board top-1 in
  pre-release [`camera-agent-paged-20261212-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/camera-agent-paged-20261212-r1)).

## Inputs & environment variables

All donor and output paths are configurable via environment variables or CLI
flags:

```bash
export PICO_DONOR_N24_OM=/path/to/decode.om
export PICO_DONOR_HEAD_OM=/path/to/head_flat.om
export PICO_DONOR_N1_OM=/path/to/layer0_ctx256.om
export PICO_PAGED_OUT_DIR=models/paged
export MINICPM5_MODEL_DIR=/path/to/minicpm5-1b

# 1. Compile 24-layer Native-S8 Paged suite (decode + verify_b8 + prefill_b32)
PYTHONPATH=experimental python3 -m zero_atc_compiler.paged_s8_n24

# 2. Compile Batch-8 W8 verifier head & 30K W4-PLUT draft head
PYTHONPATH=experimental python3 -m zero_atc_compiler.head_flat_b8
PYTHONPATH=experimental python3 -m zero_atc_compiler.head_draft_30k_w4 \
  --vocab-npy work/eagle/draft_vocab_ids_30720.npy --batch-b 4

# 3. Compile 1-Layer EAGLE-NPU (w4 / hybrid / w8) from trained checkpoint
PYTHONPATH=experimental python3 -m zero_atc_compiler.eagle_layer_n1_s8 \
  --ckpt work/eagle/eagle1l_minicpm5.pt --mode all
```

Prebuilt board-verified `.om` files are published in the pre-release
[`paged-eagle-20261211-r1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/paged-eagle-20261211-r1)
with `SHA256SUMS.paged-eagle`.
