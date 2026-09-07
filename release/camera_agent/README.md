# Camera-agent delivery evidence

This directory is a separate, **unqualified camera-finetune handoff**, not a stock
release replacement. The pending manifest template in this directory still
records all three configurations as `MISSING_CAMERA_OM` / `NOT_TESTED`: it has
not yet been populated with the external lab artifacts. This is template status,
not the current testing status: all three initial camera decodes exist; the
Euler Pi 8K/10K strict11 captures (2026-09-06) read 357/365 and 360/365 under
the v2 forced top-1 rule and are cross-board reference only; 16K was
interrupted by host network loss during G07. See the opening README for
measured results. No camera OM, checkpoint weights,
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
Matching the model's reference proves **fidelity to the HF golden, not
compliance**: it does not prove valid or safe camera actions. The 11 references
were generated under our 2026-09-04 tool contract, and 10 of them violate that
schema; the app's fail-closed filter rejects them by design (a runtime safety
property, not an OM defect). Whether they match the customer's training-time
tool contract is unknown — see the question below. Never dispatch this corpus.

## Lightweight validation

From the repository root, with Python 3.10 or newer (standard library only):

```sh
python3 release/camera_agent/validate_manifest.py --check-only
python3 release/camera_agent/validate_manifest.py
```

The first command accepts an honest pending or completed-but-unqualified
manifest. The second is the qualification gate and currently must exit nonzero.
Neither command runs inference. The validator binds artifact sizes/SHA-256,
re-reads them before returning, and recounts the reported per-step decisions; it
does **not** independently recompute full-vocabulary raw logits. A completed
comparison must also carry a hash-bound independent numeric-audit receipt. That
audit must be produced by an actual separate audit, never fabricated or treated
as a substitute for one.

## Release gate v2 (`forced_top1_agreement.v2`)

Manifest schema `camera-agent-release.v2`; comparison schema
`camera-agent-context-comparison.v2`; audit receipt schema
`camera-agent-context-audit.v2`. For each context configuration the validator
counts, over the 365 golden generation steps (EOS decisions included), how many
`forced_device_top1_token_ids` equal the golden `generated_ids`, and the
configuration qualifies when the count is **>= 362**. The count is summed over
the 11 cases per configuration, not judged per case. Cosines and free-text /
token / EOS / finish-reason exactness are validated structurally and returned
under `report`; they never decide qualification. The manifest's per-context
`forced_top1_agreement_count` must equal the recount and `qualified` must follow
it. v1 manifests, comparisons and receipts are refused with no upgrade path: v1
evidence carries no per-step device decisions and cannot be re-labelled.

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

The comparison JSON schema is `camera-agent-context-comparison.v2`, with exactly
`schema`, `completed: true`, `context_tokens`, `checkpoint_sha256`,
`golden_sha256`, `decode_sha256`, `reference_scope`, `input_contract_sha256` and
`cases`. `reference_scope` is `short_prompt_camera11_on_context_configuration`.
The input-contract hash uses UTF-8 JSON, sorted keys, compact separators and
unescaped Unicode. All checkpoint and golden identities must match this handoff.

Each of the 11 ordered cases contains exactly `sequence`, `input_ids_sha256`
(compact JSON encoding of the complete integer input-ID array), `generated_text`,
`generated_ids` (including EOS when present), `finish_reason`, `eos_token_id`
(null on length exhaustion), `forced_device_top1_token_ids`, `forced_cosines`,
and `free_aligned_cosines`. `forced_device_top1_token_ids` is the device's
argmax at every golden step while the golden prefix is teacher-forced, one
integer per golden generation step including the EOS decision; it is what the
gate counts. Cosines are raw full-vocabulary comparisons against the same CPU
full prefix, one per decision including EOS; they are report-only. Forced
arrays have the golden generation length.
Free arrays stop after the first differing generated token's decision: subsequent
input prefixes differ and must not be compared numerically across trajectories.

The audit receipt contains exactly `schema: "camera-agent-context-audit.v2"`,
`status: "PASS_INDEPENDENT_AUDIT"` and `comparison_sha256`. Audit PASS means the
comparison was independently verified, not that its accuracy passed. Preserve
the actual comparison/auditor/raw-data provenance with the testing delivery;
this compact receipt alone is not the underlying numeric evidence.

The gate computes each context's qualification rather than trusting a label:
the forced top-1 agreement count must be **at least 362 of 365**; 361 fails.
Completed evidence below the threshold is allowed but `qualified` must remain
false. Release `qualified` is true only when all three context configurations
pass; it never grants camera execution or long-history qualification.

## Euler Pi evidence is cross-board reference only

The 2026-09-06 Euler Pi 8K/10K captures, re-projected with the v2 auditor on
2026-09-08, read **357/365** and **360/365** forced top-1 agreements. They are
kept as cross-board reference evidence and are never release inputs: the
payload preparer admits only comparisons whose captured board identity is the
target board (Orange Pi Ai Fly, machine_id `a3855d88…`) audited by the
target-board auditor, each `provenance.json` records that identity under
`capture_board`, and no v1 portable projection is ever admitted.

## Question for the customer / 向客户的问题

**EN.** The 11 reference outputs in this handoff were generated by LiteLM-M
(checkpoint `ccdd9b95…`) under *our* 2026-09-04 tool contract (tool-set SHA-256
`4f8958ea018dd78a0df25a8365f242df8f78e0d471cff53832312c1693af059a`: `ptz_move`,
`camera_zoom`, `camera_focus`, preset and stop; no iris tool). The model
consistently emits parameters this contract does not define (`action`,
`duration`, `angle`), so the fail-closed filter rejects 10 of the 11 outputs.
That rejection is a runtime safety property of the app and will not be changed
to accept them. The one thing we need from you: **what tool contract was
LiteLM-M trained with — function names, parameter names, types, value ranges,
and the system prompt?** With it we will re-render the prompts, publish a new
golden version (never overwriting this one) and re-run the fidelity gate. Until
then this delivery claims fidelity of the OM to the HF golden only, not
compliance of the model with any camera tool schema.

**中文。**本交付件中的 11 条参考输出由 LiteLM-M（checkpoint `ccdd9b95…`）在
*我方* 2026-09-04 工具契约下生成（工具集 SHA-256
`4f8958ea018dd78a0df25a8365f242df8f78e0d471cff53832312c1693af059a`：`ptz_move`、
`camera_zoom`、`camera_focus`、预置位与停止，无光圈工具）。模型持续输出该契约
未定义的参数（`action`、`duration`、`angle`），因此 fail-closed 过滤器拒绝了 11
条中的 10 条。该拒绝是应用的运行时安全属性，不会为了接受这些输出而修改。我们
唯一需要贵方确认的是：**LiteLM-M 训练时使用的工具契约是什么——函数名、参数名、
类型、取值范围与 system prompt？**有了它，我们将重新渲染提示词、发布新版本 golden
（不覆盖本版本）并重跑保真门。在此之前，本交付只声明 OM 对 HF golden 的保真度，
不声明模型对任何摄像头工具 schema 的合规性。
