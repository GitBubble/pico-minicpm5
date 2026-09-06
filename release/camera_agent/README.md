# Camera-agent delivery evidence

This directory is a separate, **unqualified camera-finetune handoff**, not a stock
release replacement. The pending manifest template in this directory still
records all three configurations as `MISSING_CAMERA_OM` / `NOT_TESTED`: it has
not yet been populated with the external lab artifacts. This is template status,
not the current testing status: all three initial camera decodes exist, 8K/10K
strict11 comparisons completed with accuracy FAIL, and 16K was interrupted by
host network loss during G07. See the opening README for measured results.
No camera OM, checkpoint weights,
SDK libraries, board credentials or hardware-control permission is included.

`cpu_short_prompt_golden.json` preserves all 11 user prompts, their original
numbering (including both label 3 entries), complete rendered prompts/input IDs,
verbatim original HF CPU FP32 output text/token IDs and terminal EOS decisions.
It was extracted without new inference from the sealed source report identified
by SHA-256 inside the JSON. The portable subset intentionally omits local paths,
per-step logits and large binary references; the original report is not bundled.
The rendered prompts already contain the system/tool contract. Preserve it and
do not silently repair the model's XML or reinterpret legacy parameters.

These are **822–826-token, no-conversation-history inputs**, not 8K/10K/16K
long-history golden trajectories. Replaying them on a larger-context OM tests
that configuration's short-prompt behavior only. Long-history status remains
`NOT_TESTED` even if every short-prompt configuration later qualifies.
Matching the model's reference does not prove valid/safe camera actions; some
recorded outputs violate the supplied tool schema. Never dispatch this corpus.

## Lightweight validation

From the repository root, with Python 3.10 or newer (standard library only):

```sh
python3 release/camera_agent/validate_manifest.py --check-only
python3 release/camera_agent/validate_manifest.py
```

The first command accepts an honest pending or completed-but-failed manifest.
The second is the qualification gate and currently must exit nonzero. Neither
command runs inference. The validator binds artifact sizes/SHA-256, re-reads
them before returning, and checks reported metrics; it does **not** independently
recompute full-vocabulary raw logits. A completed comparison must also carry a
hash-bound independent numeric-audit receipt. That audit must be produced by an
actual separate audit, never fabricated or treated as a substitute for one.

## Filling real evidence later

All file records are `{path, bytes, sha256}` relative to this directory. Missing
files, escaping paths, stock checkpoint identity, stale report bindings, unknown
fields and unsupported qualification claims fail closed. Do not add dummy OM
hashes or change the pinned golden to make a result pass.

For an available context, set `camera_om_status` to `AVAILABLE` and `camera_om` to
`{role: "decode", context_tokens, checkpoint_sha256, file}` using the actual
camera decode OM. It may remain `NOT_TESTED` with null `test_evidence`. After
real testing set `test_status` to `COMPLETED`; `test_evidence` contains file
records named `comparison` and `independent_audit`.

The comparison JSON schema is `camera-agent-context-comparison.v1`, with exactly
`schema`, `completed: true`, `context_tokens`, `checkpoint_sha256`,
`golden_sha256`, `decode_sha256`, `reference_scope`, `input_contract_sha256` and
`cases`. `reference_scope` is `short_prompt_camera11_on_context_configuration`.
The input-contract hash uses UTF-8 JSON, sorted keys, compact separators and
unescaped Unicode. All checkpoint and golden identities must match this handoff.

Each of the 11 ordered cases contains exactly `sequence`, `input_ids_sha256`
(compact JSON encoding of the complete integer input-ID array), `generated_text`,
`generated_ids` (including EOS when present), `finish_reason`, `eos_token_id`
(null on length exhaustion), `forced_cosines`, and `free_aligned_cosines`.
Cosines are raw full-vocabulary comparisons against the same CPU full prefix,
one per decision including EOS. Forced arrays have the golden generation length.
Free arrays stop after the first differing generated token's decision: subsequent
input prefixes differ and must not be compared numerically across trajectories.

The audit receipt contains exactly `schema: "camera-agent-context-audit.v1"`,
`status: "PASS_INDEPENDENT_AUDIT"` and `comparison_sha256`. Audit PASS means the
comparison was independently verified, not that its accuracy passed. Preserve
the actual comparison/auditor/raw-data provenance with the testing delivery;
this compact receipt alone is not the underlying numeric evidence.

The gate computes each context's qualification rather than trusting a PASS label:
every forced and prefix-aligned free cosine must be **strictly greater than 0.99**,
and free text, token IDs, EOS and finish reason must each exactly match. `0.99`
fails. Completed FAIL evidence is allowed but `qualified` must remain false.
Release `qualified` is true only when all three context configurations pass;
it never grants camera execution or long-history qualification.
