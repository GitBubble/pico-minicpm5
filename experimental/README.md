# Experimental extensions

[中文](README.zh-CN.md)

This directory holds extensions that sit outside the default ONNX-to-ATC
three-handle pipeline:

| Subdirectory | Role | Status |
|---|---|---|
| [`zero_atc_compiler/`](zero_atc_compiler/README.md) | Zero-ATC PICO ISA binary compilers for Native-S8 PagedAttention (`decode`, `verify_b8`, `prefill_b32`), Batch-8 `head_flat`, 30K W4-PLUT draft head, and 1-Layer EAGLE-NPU (`w4`/`hybrid`/`w8`) | Board-verified on Euler Pi 2.0 (Hi3403/SS928V100) |
| [`eagle_train/`](eagle_train/README.md) | Zero-leakage `V_draft = 30,720` vocabulary builder, sequence-level dataset extraction, parallel `K=4` TTT MPS training, and 11-prompt held-out oracle evaluation for `Eagle1LayerDrafter` | Verified (`95.74%` held-out vocab coverage; `17.63 tok/s` board mean, `22.56 tok/s` code) |

## Historical note on OM post-linking

Binary OM post-linking of independently compiled layers is still not part of
the default ATC three-handle build pipeline. The accepted three-handle release
composes all 24 decoder layers at the ONNX graph level before calling ATC.
The `zero_atc_compiler/` tools instead transform already-qualified donor OM
executables (`decode.om`, `head_flat.om`, `layer0_ctx256.om`) at the DPICO
instruction-stream and parameter-table level with full parity, branch
relocation, Item-TLV patching, and board-level cosine / end-to-end verification.
See [`docs/PAGED_ATTENTION_AND_EAGLE_NPU.md`](../docs/PAGED_ATTENTION_AND_EAGLE_NPU.md).
