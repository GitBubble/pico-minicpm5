# Camera-agent delivery evidence

This directory is a separate, **unqualified camera-finetune handoff**, not a stock
release replacement. The pending manifest template in this directory still
records all three configurations as `MISSING_CAMERA_OM` / `NOT_TESTED`: it has
not yet been populated with the external lab artifacts. This is template status,
not the current testing status: all three initial camera decodes exist; the
Euler Pi 8K/10K strict11 captures (2026-09-06) read 357/365 and 360/365 under
the v2 forced top-1 count (single captures) and are cross-board reference only;
16K was interrupted by host network loss during G07. Release evidence is now
a K=3 consensus of three independent target-board captures per context (gate
v2.1 below). See the opening README for measured results. No camera OM, checkpoint weights,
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

## Release gate v2.1 (`forced_top1_agreement.v2.1`, K=3 consensus)

Manifest schema `camera-agent-release.v2.1`; comparison schema
`camera-agent-context-comparison.v2.1`; audit receipt schema
`camera-agent-context-audit.v2.1`. **Rule: K=3 independent captures, per-step
2-of-3 consensus; unstable steps count as disagreement.** For each context
configuration the evidence is three independent complete captures on the
target board, each with its own independent raw audit. At every one of the
365 golden generation steps (EOS decisions included) the consensus decision is
the mode of the three device top-1 decisions when at least two agree, otherwise
`null` (unstable). The validator counts how many consensus decisions equal the
golden `generated_ids` — a `null` never counts — and the configuration
qualifies when the count is **>= 362**. The count is summed over the 11 cases
per configuration, not judged per case. Each capture's own count
(`per_capture_counts`), cosines and free-text / token / EOS / finish-reason
exactness (for every capture) are validated structurally and reported; they
never decide qualification. The manifest's per-context
`forced_top1_agreement_count` and `per_capture_counts` must equal the
comparison's consensus block and its recount, and `qualified` must follow it.

Why a consensus (user ruling 2026-09-08): the target board's Vector datapath
is not bit-repeatable on the same input — the same decode returns one of a few
byte patterns from lane 15 of a Vector reduction, so a single strict11 capture
can flip boundary decisions either way. The v2 single-capture gate is
therefore superseded, not relaxed: the threshold and the reference stay, and
the estimator becomes the majority of three independent captures. See the
known issue below.

v1 and v2 manifests, comparisons and receipts are refused with no upgrade path:
v1 evidence carries no per-step device decisions, and a v2 single-capture
projection cannot be re-labelled as a consensus — it must be one of three
captures projected by `consensus_strict_camera11_context.py` (gate working
directory), which also writes the consensus receipt.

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

The comparison JSON schema is `camera-agent-context-comparison.v2.1`, with
exactly `schema`, `completed: true`, `context_tokens`, `checkpoint_sha256`,
`golden_sha256`, `decode_sha256`, `reference_scope`, `input_contract_sha256`,
`cases` and `consensus`. `reference_scope` is
`short_prompt_camera11_on_context_configuration`. The `consensus` block carries
exactly `k: 3`, `rule` — which must be this exact string, byte for byte:

```text
per-step mode of K independent captures; a step without a 2-of-K majority is null and counts as a disagreement
```

— the three `source_portable_sha256s` / `source_receipt_sha256s` /
`source_audit_sha256s` (the raw-audit SHAs must be distinct: three independent
captures), `per_capture_counts`, `min_count`, `max_count`, `consensus_count`,
`unstable_steps_total`, `per_case_unstable_steps` (11 entries), `capture_board`
(`machine_id`, `hostname`, `device_tree_model` — the stable target-board
identity), `capture_boot_ids` (three boot ids; they may differ, the board
reboots spontaneously, and are recorded rather than bound) and
`capture_sessions` (three records of `board_report_sha256`,
`board_output_root_sha256`, `bench_lock_tag`, `boot_id`; the two SHA fields
must be pairwise distinct — that is what makes the three captures three
independent board capture sessions rather than three re-derivations of one,
and the boot ids must equal `capture_boot_ids` in order). Device output is
deliberately not part of that test: a byte-repeatable board that emits
identical logits in all three genuine sessions still qualifies.
The input-contract hash uses UTF-8 JSON, sorted keys, compact separators and
unescaped Unicode. All checkpoint and golden identities must match this handoff.

Each of the 11 ordered cases contains exactly `sequence`, `input_ids_sha256`
(compact JSON encoding of the complete integer input-ID array), `generated_text`,
`generated_ids` (including EOS when present), `finish_reason`, `eos_token_id`
(null on length exhaustion), `forced_device_top1_token_ids`, `forced_cosines`,
`free_aligned_cosines` and `free_outputs_per_capture`.
`forced_device_top1_token_ids` is the per-step consensus of the three captures'
argmax decisions at every golden step while the golden prefix is
teacher-forced — one entry per golden generation step including the EOS
decision, an integer where at least two captures agreed and `null` otherwise;
it is what the gate counts, and the number of `null` entries in a case must
equal that case's entry in `consensus.per_case_unstable_steps`. The v2 free
fields (`generated_text`, `generated_ids`, `finish_reason`, `eos_token_id`) and
both cosine arrays are carried from capture 1; `free_outputs_per_capture` lists
those four free fields for every capture (capture 1 first, identical to the
top-level fields). Cosines are raw full-vocabulary comparisons against the same
CPU full prefix, one per decision including EOS; they are report-only. Forced
arrays have the golden generation length.
Free arrays stop after the first differing generated token's decision: subsequent
input prefixes differ and must not be compared numerically across trajectories.

The audit receipt contains exactly `schema: "camera-agent-context-audit.v2.1"`,
`status: "PASS_CONSENSUS_OF_3_INDEPENDENT_AUDITS"`, `comparison_sha256` (the
consensus comparison file), `source_portable_sha256s` and
`source_receipt_sha256s` (the three v2 portable comparisons and their receipts,
equal to the comparison's `consensus.source_portable_sha256s` /
`consensus.source_receipt_sha256s`) and `capture_sessions` (equal to the
comparison's `consensus.capture_sessions`), so the receipt names *which* three
captures were projected and not only which file. It
means the three captures were each independently audited and projected into
this consensus, not that accuracy passed. Preserve the actual per-capture
comparison/auditor/raw-data provenance with the testing delivery; this compact
receipt alone is not the underlying numeric evidence. Manifest context rows
carry `consensus_k: 3` and `per_capture_counts` (null until completed).

The gate computes each context's qualification rather than trusting a label:
the forced top-1 agreement count must be **at least 362 of 365**; 361 fails.
Completed evidence below the threshold is allowed but `qualified` must remain
false. Release `qualified` is true only when all three context configurations
pass; it never grants camera execution or long-history qualification.

## Euler Pi evidence is cross-board reference only

The 2026-09-06 Euler Pi 8K/10K captures, re-projected with the v2 auditor on
2026-09-08, read **357/365** and **360/365** forced top-1 agreements. They are
single captures and are kept as cross-board reference evidence, never release
inputs: they cannot form a v2.1 consensus, the payload preparer admits only
capture chains whose board identity is the target board (Orange Pi Ai Fly,
machine_id `a3855d88…`) audited by the target-board auditor, each
`provenance.json` records that identity under `capture_board` together with
every capture's boot id, and no v1 or v2 portable projection is ever admitted
as release evidence.

## Known issue: target-board Vector non-determinism

The same fixed-input decode on the Orange Pi Ai Fly board does not return
byte-identical results. The Phase-1 characterization localizes the drift to
the layer-6 **Vector stage upstream of the softmax** — either `L6_scale`
(fused Clip / Mul(1/√128) / Clip, S16 → FP16 → S16) or `L6_mask_add` (the
vvadd against the attention mask); the tap that would separate those two was
not run. Its signature is that **every drifting element has index ≡ 15 (mod 16)**
— the last lane of each 16-element group — and flips by exactly **±1 code**,
with drift seen on all 16 rows (2 channels × 8 heads), on byte-identical
input. The Cube MatMul output that
feeds the stage (`L6_qk:0`) is byte-stable across the 18 decodes of the
scores-tap campaign (one cell, 6 processes × 3 decodes, 153/153 exact pairs),
and the softmax
itself is deterministic given its input, so the softmax output (`L6_probability`,
two fixed lane-15 sites) drifts only because its input already did. Cache mode,
process boundary, an inserted `bar.p8`, NPU clock and supply are ruled out with
evidence, and the same `.om` is byte-repeatable on the vendor SS928V100 DEMO
board (1448 raw files, 0 changed, two full strict11 captures on two days) — so
the runtime/SDK, not the OM, is the attributed source, and no Tier-0 byte edit
of ours can reach the mechanism.

Both artifacts live in the gate working directory and are **not** part of this
repository:

| artifact | bytes | sha256 |
|---|---:|---|
| `reports/orangepi-l6-repeatability-phase1-verdict-r1-20260908.json` (Phase-1 verdict: PV and masked taps, 54 decodes; records the Cube output as a candidate still to be discriminated) | 11185 | `23f172f921f00cdc4912fa1baa10ae1e28f1e6e577a18370427d09def7c40c51` |
| `reports/orangepi-l6-phase1b-d1-r1-20260908.json` (scores tap: the 18-decode campaign that made the Cube output byte-stable and excluded it) | 28759 | `44b68bb24620e6a65e11a713f0ce56a2e7da740bda9a7e16eed27ba756d51035` |
| `ORANGEPI_LANE15_VECTOR_NONDETERMINISM_REPORT_20260908.md` (vendor-facing report, written 2026-09-08) | 67309 | `d55dcbe7fa6e7afe98078cf995cf82b80c3468cd0e7d32b241678336d1ea70a8` |

Until the vendor or the community runtime maintainer resolves it, the release
evidence for this board is the K=3 consensus described above, and every
consensus comparison reports how many steps were unstable.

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
