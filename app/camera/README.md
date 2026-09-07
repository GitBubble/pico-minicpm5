# LiteLM-M camera adapter

This is an isolated **dry-run-only** application for the MiniCPM5-1B LiteLM-M
camera finetune, not a renamed stock MiniCPM5 deployment. It connects the existing
merged native runtime to the frozen camera prompt/tool contract — our 2026-09-04
contract; the customer's training-time contract is unknown (see the question in
the [delivery evidence](../../release/camera_agent/README.md)). It never loads a
camera driver, executes a tool, repairs model text, guesses missing arguments or
generates a canned answer. SDK libraries and model files are release-external.

The supported configuration sizes are exactly **8192, 10240 and 16384 tokens**.
A context/profile name is not qualification. Each configuration needs its own
actual camera decode OM and explicit matching prefill/head/assets. Missing or
hash-mismatched artifacts fail before tokenizer/runtime admission. This directory
contains no OM and does not claim those configurations have passed a board test.
See [delivery evidence](../../release/camera_agent/README.md) for their status.

For the five published camera bundles, follow the
[installation guide](../../docs/CAMERA_AGENT_INSTALL.zh-CN.md) and use their
`evidence/ctxC/artifact-paths.json`. The mapping below is a custom-layout example,
not the layout of those bundles.

## Seal a deployment

Run on the target deployment, with the intended runtime environment already set.
The manifest pins each file's bytes/SHA-256, current-checkout Python sources, and
`LD_LIBRARY_PATH`, `LD_PRELOAD`, `PYTHONPATH`. Source paths are fixed to this checkout;
there is no fallback to another checkout's runtime. Executor and library records
use absolute paths and must be regenerated after relocation. All model/asset paths
are relative to `--deployment-root` and cannot escape through `..` or symlinks.

Prepare an artifact-path mapping with exactly these roles:

```json
{
  "decode": "models/camera/ctx8192/decode.om",
  "prefill": "models/camera/prefill.om",
  "head": "models/camera/head_flat.om",
  "embedding": "assets/camera/token_embedding.f16.bin",
  "tokenizer": "assets/camera/tokenizer.json",
  "chat_template": "assets/camera/chat_template.jinja",
  "conversion_evidence": "evidence/camera-ctx8192-conversion.json"
}
```

The conversion evidence must be a genuine build receipt, not a relabelled stock
model. Its required fields are `schema: pico.minicpm5.camera-conversion-binding.v1`,
`checkpoint_sha256` (the fixed LiteLM-M weight hash, `ccdd9b95…48af8e`), `context`,
`prefill_context`, and `artifact_sha256`, mapping the first six roles above to
their full SHA-256 values. Additional build/source provenance may be retained.
This is hash-bound owner-declared conversion provenance, **not an independent
mathematical proof of the conversion or a numerical accuracy certificate**.

```sh
python3 app/camera/seal_manifest.py \
  --deployment-root "$CAMERA_DEPLOYMENT" \
  --context 8192 --prefill-context 1024 \
  --artifact-paths camera-artifact-paths.json \
  --executor "$CAMERA_EXECUTOR" \
  --library "$CAMERA_ACL_LIBRARY" --library "$CAMERA_RUNTIME_LIBRARY" \
  --output camera-deployment.json
```

Supply all required runtime libraries, including any preloaded library, using
repeated `--library`. The command refuses overwrite and prints the sealed
manifest's full SHA. It reads/hashes files but never compiles or loads a model.
Changing an app source, artifact or environment requires a new manifest. Do not
reuse a manifest from another context. Do not fabricate missing artifact hashes.

## Run real inference, with no hardware action

```sh
python3 app/camera/camera_agent.py \
  --manifest camera-deployment.json --manifest-sha256 "$CAMERA_MANIFEST_SHA256" \
  --deployment-root "$CAMERA_DEPLOYMENT" --context 8192 \
  --prompt '摄像头左转' --max-new-tokens 128
```

Requires the repository's optional tokenizer dependencies (`tokenizers`, `jinja2`)
and a compatible board executor/runtime. This command performs **real model
inference** once. Diagnostics go to stderr; one JSON result goes to stdout only
after session close and postflight file/hash checks. It uses the current
`app/src/merged_board_server.py.Merged` through `MergedJsonlRunner`, with exact
K/V/hidden slots `0,1,2`, explicit prefill context and no prefix reuse. It does not
invoke a compiler. Tokenization/budget checks precede native model loading.

The underlying JSONL ABI still labels its protocol model field `minicpm5-1b`;
that field is **not checkpoint identity**. The public result is `litelm-m-camera`
with the full sealed camera authority. The stock OpenAI HTTP facade is not
automatically promoted or renamed by this adapter.

Result fields intentionally separate the evidence:

| Field | Meaning |
|---|---|
| `raw` | Native generated IDs including EOS, unchanged structured-decoded text, original stop reason. Only terminal EOS is omitted from text, as in the CPU Golden. |
| `parsed` | Exact schema check of the emitted XML; `VALID_SCHEMA`, `NO_CALL` or `REJECTED`. Not a user-intent/safety decision. |
| `dry_run` | Proposed schema-valid call only; hardware dispatch count is always zero and user-intent authorization remains unverified. |
| `qualification` | Explicitly false/unmeasured numerical, camera-business and full-context claims. |

MiniCPM emits `<function name="…"><param name="…">…</param></function>`.
OpenAI's public tool-call format is JSON (`tool_calls`), not a standard “OpenAI
XML” dialect. This adapter does not replace XML with guessed calls. It rejects
unknown functions/parameters, missing fields, invalid types/ranges/enums,
duplicates, multiple calls, nested XML, declarations and incomplete generation.
CDATA parameter text is supported. The frozen focus schema's `oneOf` branches are
checked exactly. Narration mixed with a call is retained in `raw`, but rejected
as an ambiguous tool envelope instead of being silently removed.

The frozen tool set has PTZ, zoom, focus, preset and stop, **no iris tool**. Ten
of the eleven recorded CPU outputs violate this frozen schema; the sixth is
ordinary text. Those eleven outputs are kept in `camera_contract.json` as `cases` (the file
is byte-bound by the frozen board capture scripts); the sibling
`camera_contract_provenance.json` records that they are HF-golden fidelity
references for the OM, not compliance examples, that the tool contract was
authored by this project on 2026-09-04 and the customer's training-time
contract is unknown, and that the filter's rejections are a runtime safety
property, not a model or OM failure.
That does not mean CPU generation failed or that OM differs from
CPU. Keep numerical/text equivalence, schema correctness and safe user-intent
handling separate. A schema-valid call to a “do not move” prompt is still not
authorized, and this adapter cannot dispatch it. Whether these outputs match
the customer's training-time tool contract is unknown — see the customer
question in the [delivery evidence](../../release/camera_agent/README.md).

## Lightweight tests and their boundary

```sh
python3 -m pytest tests/test_camera_agent.py
LITELM_CAMERA_TOKENIZER_ASSETS="$CAMERA_TOKENIZER_ASSETS" \
  python3 -m pytest tests/test_camera_agent.py
```

Without that environment variable, only the real-tokenizer test is skipped.
With it, the actual pinned tokenizer/template must reproduce all eleven frozen
rendered prompts byte-for-byte and input IDs exactly, and decode every Golden
output including XML faithfully. This loads no model weights. The other tests
use synthetic files and Fake native/tokenizer boundaries: they are **not board,
funcsim, numerical, long-history or full app end-to-end tests**.

The packaged eleven cases are short prompts (822–826 input tokens), not 8K/10K/
16K histories. Repeating them with a larger-context OM tests that configuration's
short-prompt behavior only. The CLI has no conversation compaction, automatic
tool loop, HTTP camera service or hardware execution mode.
