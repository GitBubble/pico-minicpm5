# Changelog

[中文](CHANGELOG.zh-CN.md)

## Unreleased

### camera_agent: release gate v3 (one capture per context)

- Release gate v3 (`camera-agent-release.v3`, gate `forced_top1_agreement.v3`,
  comparison `camera-agent-context-comparison.v3`, receipt
  `camera-agent-context-audit.v3` / `PASS_INDEPENDENT_RAW_AUDIT`) **replaces**
  the K=3 consensus gate v2.1. User ruling 2026-09-08: one capture per context
  is enough (「不用测2次，一次够了」). The threshold (>= 362 of 365 forced-prefix
  decisions, EOS included) and the HF CPU FP32 golden reference are unchanged;
  the evidence per context becomes **ONE complete strict11 capture on the target
  board, independently raw-audited**. v2.1 was replaced rather than bypassed:
  shipping one capture inside a schema that says "consensus of 3 independent
  captures" would be false labelling, so the consensus vocabulary is gone and
  v1, v2 **and** v2.1 manifests, comparisons and receipts are each refused by
  name with no upgrade path.
- The comparison's `consensus` block is replaced by a `capture` block (`board`,
  `boot_id`, `board_report_sha256`, `board_output_root_sha256`,
  `bench_lock_tag`, `raw_audit_sha256`) plus the projector's own
  `forced_top1_agreement_count`, which the validator recounts. The receipt binds
  that same `capture` block, so it names *which* board capture was audited.
  Cases lose `free_outputs_per_capture`; `forced_device_top1_token_ids` is again
  one capture's decisions, always an integer, never a `null` unstable step.
  Manifest rows drop `consensus_k` / `per_capture_counts` and gain
  `capture_board` / `capture_boot_id`.
- **Mandatory honesty field.** The gate record carries a
  `single_capture_sampling_caveat` block (`evidence_captures_per_context: 1`,
  `device_repeatability: "characterized non-deterministic"`, what varies,
  `count_is_one_sample: true`, a reproducibility statement and the three pinned
  characterization artifacts with sizes and SHA-256). The validator refuses a
  manifest that omits or edits it, and repeats it in its own verdict JSON: a
  single capture's `forced_top1_agreement_count` is **one sample** of a device
  whose per-step decisions vary between runs, never a reproducible number.
- **Same-day history, recorded rather than hidden.** Gate v2.1 (K=3 consensus)
  was designed, implemented, tested and documented on 2026-09-08 and was
  replaced by v3 the same day, on the user's ruling that one capture per context
  is enough. No v2.1 payload was ever published, and no v2.1 evidence was ever
  captured on the target board. Its entry below is kept intact as history; the
  K=3 consensus projector itself is kept in the gate working directory, unused
  by the release path, in case repeat captures are ever required. What it cannot
  do is make one capture look like three, which is why v3 replaced it instead of
  reusing its schema.
- Kept from the previous round: the target-board identity pin lives in the
  validator a third party runs; boot ids are recorded and never pinned; every
  failure honours the one-line REJECTED JSON contract (KeyboardInterrupt and
  SystemExit still propagate); non-string OM paths, `long_history_status:
  NOT_TESTED` and `camera_dispatch_allowed: false` are unchanged; `--check-only`
  still accepts a structurally valid unqualified manifest while the default
  refuses it.

### camera_agent: release gate v2.1 (K=3 consensus, superseded by v3)

- Release gate v2.1 (`camera-agent-release.v2.1`, gate
  `forced_top1_agreement.v2.1`) supersedes v2 without relaxing it: the
  threshold (>= 362 of 365 forced-prefix decisions, EOS included) and the HF
  CPU FP32 golden reference stay, but the evidence per context becomes **K=3
  independent captures on the target board with a per-step 2-of-3 consensus;
  a step without a majority is null and counts as a disagreement**. The
  comparison schema `camera-agent-context-comparison.v2.1` adds a `consensus`
  block (k, rule, the three source portable/receipt/audit SHAs, per-capture
  counts, consensus count, unstable steps, capture board and boot ids) and
  `free_outputs_per_capture` per case; the receipt schema
  `camera-agent-context-audit.v2.1` (`PASS_CONSENSUS_OF_3_INDEPENDENT_AUDITS`)
  binds the three source receipts; manifest rows gain `consensus_k: 3` and
  `per_capture_counts`. v1 and v2 (single-capture) manifests, comparisons and
  receipts are refused with no upgrade path.
- Reason (user ruling 2026-09-08): the Orange Pi Ai Fly board's Vector datapath
  is not bit-repeatable on the same input (lane-15 non-determinism: ±1-code
  flips on every element with index ≡ 15 mod 16, entering the layer-6 Vector
  stage `L6_scale` / `L6_mask_add` upstream of the softmax). It is recorded as
  a known issue in `release/camera_agent/README.md`; the vendor-facing report
  `ORANGEPI_LANE15_VECTOR_NONDETERMINISM_REPORT_20260908.md` (67309 B, sha256
  `d55dcbe7…`) exists in the gate working directory.
- The Euler Pi 8K/10K captures remain single-capture cross-board reference
  (357/365, 360/365 under the v2 count); they cannot form a v2.1 consensus.

### camera_agent: release gate v2 (forced top-1 agreement)

- Release gate v2 (`camera-agent-release.v2`, gate `forced_top1_agreement.v2`):
  a context configuration qualifies when at least 362 of its 365 forced-prefix
  device top-1 decisions (EOS included) agree with the original HF CPU FP32
  golden greedy token. Full-vocabulary cosines and free text/token/EOS/finish
  exactness are report-only. v1 manifests, comparisons and audit receipts are
  refused with no upgrade path.
- `app/camera/camera_contract.json` stays byte-identical (the frozen board
  capture scripts bind its schema, keys and `cases` roster). Its reframe lives
  in the new sibling `app/camera/camera_contract_provenance.json`: the contract
  SHA, `input_contract_provenance` (authored 2026-09-04 by this project,
  customer training contract UNKNOWN, runtime role fail-closed dry-run filter)
  and the note that the 11 `cases` are OM fidelity references, not compliance
  examples. `camera_agent.py` is unchanged.
- The Euler Pi 8K/10K captures of 2026-09-06 read 357/365 and 360/365 under the
  v2 rule and are cross-board reference only, never release inputs; release
  evidence is captured on the target board. The open question to the customer
  about LiteLM-M's training-time tool contract is recorded in
  `release/camera_agent/README.md`.

### Multimodal: a vision skill running beside the language model

- `describe_image` hands a picture to MiniCPM-4v-0.5B and returns a job id in
  about a millisecond, so the ctx8192 agent keeps answering while an image is
  read. The two models cannot share the NPU turn by turn — three resident OM
  handles each — so they are joined by a filesystem job queue
  (`app/src/vision_jobs.py`), one JSON file per job, every transition an
  atomic rename. A crashed worker leaves a claimed job visible rather than
  lost, and either process can restart under the other.
- `app/src/vision_worker.py` owns the 4v handles. `decode.om` declares 53
  inputs and 49 outputs against this SDK's 32-port cap and will not load, so
  there is no KV-cached decode step; generation is instead repeated prefill
  over the 200-row window with the answer so far appended. Measured on
  Hi3403, 1440x900 screenshot, 40-token cap: claimed `1.02 s`, first token
  `1.98 s`, `0.52 s` per token flat, done `22.56 s`.
- The answer streams. `VisionQueue.progress` publishes after every token, and
  the agent prompt polls with `select` instead of blocking in `input()`, so a
  description that becomes ready while the user sits idle is drawn as it is
  written. Non-tty callers — pipes, tests, recordings — get an ordinary read.
- `app/src/minicpm4v_vision.py` ports the published C++ preprocessing
  contract: 512x512 CUBIC, `(x/255-0.5)/0.5`, the 16x16 patch reshape, the
  200-token template and its two-pass mask, and a greedy longest-match
  vocabulary (the table is not BPE). The 300 MB embedding table is read by
  seek, never loaded.
- Vision is disclosed only where a worker exists and only when a turn has
  both vision intent and a named file. A tool schema is charged in prefill
  tokens on every turn that names it, so `--vision-queue` absent means the
  tool is absent, not present-and-refusing.
- New: [docs/MULTIMODAL_VISION.md](docs/MULTIMODAL_VISION.md).

### Community SDK (Orange Pi AIfly / Pegasus)

- Ubuntu 22.04 Jammy, kernel `6.6.86-hi3403`: `chat.sh` selects
  `app/glibc239/` plus `pico_persistent_acl_executor.community.bin`. Dual
  glibc — system 2.35 for Python, sidecar 2.39 for the executor only — loads
  `fmod@GLIBC_2.38` AICPU without mixing two libc in one process.
- `app/prepare_community.sh` stops LightDM and SIGTERMs `sample_gfbg`.
  Graphics userspace and inference cannot coexist; `kill -9` / `rmmod ot_vo`
  hang the board. `BUILD_DESKTOP=no` keeps the desktop from coming back.
- `app/lib-community/libpico_mmz_anyaddr.so` rewrites `IOC_MMB_ALLOC_V3`
  so OM load is not pinned to a busy MMZ base.
- Host USB IPv4 helpers `configure_orangepi_usb_ipv4.sh` /
  `install_orangepi_usb_ipv4.sh` persist `192.168.138.10/24` on the AIfly
  gadget NIC.
- `app/README.md` and `app/README.zh-CN.md` carry the two-board matrix.
  The shared ctx1024 record is the same `chat.sh --prompt '只回复 PICO_OK'
  --max-new 8` on both boards: identical token ids
  `[220, 34, 399, 48185, 84, 11552, 242, 10423]`, identical text, `CHAT_EXIT=0`
  (`app/boards/ctx1024-pico-ok.json`). Euler's 48/48 greedy / 9.96 tok/s
  gate stays Euler-only.

## 0.2.1 - 2026-08-18

### Long-context profiles and Agent integration

- Added fail-closed `ctx10240` and `ctx16384` profiles and exposed
  `CONTEXT_PROFILE=ctx8192|ctx10240|ctx16384` through `app/agent.sh`.
- Bound all three long contexts to exact descriptor-checked workspace
  retention and kept teacher-forced prompt head-skip enabled. The 4097-token
  workload passed at 8192/10240/16384 in 602.48/681.89/910.42 seconds.
- Qualified ctx8192: all public outputs are strictly above `0.98`, the frozen
  greedy suite is 48/48, and the corrected period-plus-EOS oracle is exact.
- ctx10240 remains pending (36/48 greedy and tail hidden `0.978842`); ctx16384
  remains pending (best tail hidden/K/V `0.957146/0.985295/0.967172`).
- Added guarded eager tool-output prefill, dynamic source-release/SBOM version
  handling, and v0.2.1 acceptance/release notes.

### Euler Pi factory-image bring-up

- Board scripts `app/prepare_npu.sh`, `app/board_env.sh`, `app/install_board.sh`:
  Euler Pi factory Linux inserts `ot_pqp.ko`, which is mutually exclusive with
  `ot_svp_npu`. The installer unloads pqp, loads the NPU, writes `S91pico_npu`,
  and prints Chip / SDK / Hardware on SSH login.
- Project README adds an "Euler Pi factory image" section.
- Host script `app/install_python.sh`: factory Linux has no python3. It
  downloads pinned CPython 3.10.21 aarch64 plus tokenizers/jinja2 wheels into
  `/opt/pico-minicpm5/venv` on the board.
- Host script `app/install_runtime_lib.sh`: copy `libsvp_acl.so` and siblings
  from the licensed SDK into `/root/pico_default_smoke/lib`. Factory
  `/opt/lib/npu` is the Ascend stack and will not load the executor.
- The four board SVP ACL objects now ship in `app/lib/`. `chat.sh` prefers
  them, so users do not have to hunt the SDK.

## 0.2.0 - 2026-08-17

### The executor is reproducible, and every context got faster

- The board executor is now bound to `cef4edb2…`, built from the source in this
  repository with the sanctioned `aarch64-mix210-linux-gcc` 7.3.0 toolchain and
  verified byte-identical before the manifest was written
  (`docs/EXECUTOR_BUILD.md`). `v0.1.0` pinned a binary its own source could not
  rebuild.
- It retains the workspace input across executes instead of rewriting it, so a
  decode step saves one full workspace write. Measured on all three contexts in
  one session: ctx1024 `9.46 → 9.96 tok/s` (+5.2%), ctx4096
  `6.53 → 7.81 tok/s` (+19.7%), ctx8192 `4.59 → 6.03 tok/s` (+31.6%). All 48
  greedy-oracle tokens stay identical to each profile's qualified baseline.
- The saving is proportional to the retained workspace — 5.5 / 27.6 / 54.9 ms
  against 24.6 / 98.3 / 196.6 MiB — three points on one line, which is what
  makes it a mechanism rather than a coincidence.
- Prompt ingestion, the quantity TTFT is made of, is now measured on all three:
  `79.49` / `106.28` / `144.02` ms per prompt token. The ctx1024 figure agrees
  with an independent cold-prefill measurement to `0.10%`.

### ctx4096 ships qualified under the mixed prefill-window contract

- Runtime profiles carry `context.prefill_window`; ctx4096 and ctx8192 bootstrap
  position zero on the frozen ctx1024 `prefill.om` and share `head_flat.om`,
  byte for byte. Measured directly: their position-zero transformer times agree
  to `0.39 ms`.
- ctx4096 is `qualified`; ctx8192 stays `pending` on donor-zero-extend
  calibration, with the Chinese oracle, memory envelope and long-prompt items
  still open.

### A gate that was measuring the wrong thing

- ctx8192 had carried `eos: FAIL_STRICT_SEQUENCE_MISMATCH` against a sequence
  that was never traced to the reference. Re-derived from the pinned checkpoint
  in float64, the reference writes a terminal period and stops — which ctx8192
  reproduces exactly and ctx1024 and ctx4096 do not. The expectation had been
  recorded from the first artifact that ran. `release/contexts/strict-eos-oracle.md`.

### Documentation

- A recorded board agent session on both homepages as a self-contained animated
  SVG: a tool call returning in `1.9 ms`, a context rebase, and generation at
  `9.74 tok/s`. Waits play at `4.5x` with the factor on screen and the board's
  own clock on every frame.
- `docs/QUANTIZATION_CONTRACT.md`: how a `Clip` caps ATC's IFMR range search,
  why position zero needs its own calibration family (the layer-0 MLP branch,
  not attention — the attention explanation is documented as refuted), and one
  repeated rule retracted because its own proof artifact contradicts it.
- `release/perf/` gains TTFT, the per-context phase breakdown, the superseded
  pre-unification numbers and evidence hashes for each.

## 0.1.0 - 2026-08-09

### Runtime refresh - 2026-08-10

- Added the complete bilingual Hi3403 board application under `app/`, including
  `chat.sh`, runtime sources and the executor C/Makefile build path.
- Enabled resident packed K/V scatter and byte-exact fast RoPE/embedding
  preparation without changing the three accepted OM hashes.
- Improved measured ctx1024 throughput to `9.42–9.48 token/s` with 48/48
  greedy tokens exact, EOS and Chinese prompts passing.
- Consolidated the Release layout: executor source, Makefile and demo are no
  longer duplicated as standalone assets.
- Added a resident stdin REPL (`/help`, `/reset`, `/quit`) so repeated prompts
  reuse the three loaded handles; no-argument `app/chat.sh` enters it directly.
- Streamed REPL output token-by-token, raised the initial response limit from
  32 to 128 tokens and added `/max N` with explicit limit diagnostics.
- Enabled Agent fixed system/tool-prefix resident snapshots by default after a
  Hi3403 token-exact A/B. Restoring 137 prefix tokens took `1.76 ms` and cut a
  repeated 32-token request from `26.97 s` to `12.56 s` (`53.4%`).
- Qualified deterministic context rebase on Hi3403: two long-session runs both
  compacted 12 old tool turns from `2808` to `810` tokens and returned the same
  `[18655, 4569, EOS]`; a 643-token prefix hit made the repeat `4.75x` faster.
- Skip the vocabulary head and argmax on known prompt positions before the
  last input token. A token-exact board A/B reduced cold long-prompt latency by
  `19.89%` (`86.70→69.45 s`) and the resident repeat by `19.59%`
  (`18.17→14.61 s`).
- Added a fail-closed native-prefill scheduler for the future
  `S128 -> S32 -> S16 -> strict S1 tail` path, including absolute-range,
  per-width and invocation telemetry. The accepted bundle remains S1-only
  until each wider context-specific artifact passes all numeric and board gates.
- Added `qualify-prefill-block`, which fixes the strict `>0.98` policy and
  binds S16/S32/S128 OM lineage, full K/V-row publication, absolute-position
  captures, prefill-to-decode handoff, token exactness and board evidence.
- Started the closure workflow: implement and qualify S16→S32→S128, then
  dispatch S128→S32→S16→S1. S16 input RMSNorm, RMSNorm→QKV/RoPE, C4096
  attention, and attention→layer-tail have now passed separate same-graph
  execution gates. A bounded synthetic C256 append→attention gate passes, but
  all four real-calibration/held-out executions fail numeric qualification;
  the full-C4096/B16 join also remains blocked by hidden accuracy and physical
  K/V slot order. These are the first remaining full-layer blockers.
- Added fail-closed prefill activation and MMZ admission over the actual OM,
  build manifest, qualification hashes and physical publisher ABI. Invalid or
  over-budget widths retain strict S1 only.
- Generalized resident K/V scatter to contiguous W-row FP32→FP16 RNE and made
  canonical decode cache its only commit target. Other wide handles rebuild
  prefixes through opcode 9. Wide blocks remain disabled until a complete S16
  OM qualifies.
- Added resident input-to-input copy opcode 9. All 96 channel-wise K/V prefix
  records are validated and source-invalidated before any copy, followed by
  destination flush. Runtime exposes canonical decode-cache to wide-handle
  mirroring without activating an unqualified wide artifact.
- Qualified the same-graph resident S16 attention-to-layer-tail splice in
  libinstsim: private-TEMP bridge only, zero public INOUT, 4092/4092 event edges,
  and cosine `0.99969908`.
- Passed the bounded real S16 input-RMSNorm gate with 142/142 event edges and
  cosine `0.9999759688`. The workflow now joins the complete single layer in
  one OM; neither the single-layer nor 24-layer route is claimed complete yet.
- Passed the same-OM S16 `input RMSNorm→M16 QKV/RoPE` resident splice. The
  normalized hidden and QKV activation remain private TEMP with zero public
  INOUT; event SSA is `540/540`, and Q/K/V cosine is
  `0.9999167/0.9999570/0.9999097`.
- Independently qualified the layer-0
  `RMSNorm→QKV/RoPE→dual-K/V dynamic append` component at absolute starts
  `0,1,31,4080`: no deadloop, event SSA `940/940`, and Q/K/V-publisher cosine
  above `0.9999` at every position. Its 21-input/4-output ABI publishes only
  the truthful `[1,2,16,128]` layer slice of the future `[1,48,16,128]`
  publisher; full C4096 caches have no Report. OM/ONNX/qualification SHA256 are
  `6f31c8284ecee4809eda6692fccbc20f7a6208e1b48a6aff7b4220f9ccea5294`,
  `c91308a83df6cfc4f4f5732cd8f04214b0143860ff7e6b9d5e151524a8c65b48`, and
  `a9007f1bc58d383e8a637969fb7c9a5bec30cce134c69ed37a4f86af60c03862`.
  Sentinel FP16 byte-exact status remains diagnostic only. Attention,
  single-layer, all24-pack/all-24-layer, release-runtime, and production
  readiness all remain false; this publisher-only component does not establish
  an attention consumer.
- Composed all sixteen C256 online-attention states (branch 16 is the causal
  tail) and their merge into one C4096 OM. The selected public ABI is only
  Q/full-K/full-V; 32 cache Slice nodes stay in-graph to avoid the mapper's
  32-input limit without host repacking. libinstsim completes at cosine
  `0.9998773`, event SSA `32076/32076`, and zero public intermediates. Six
  nonfatal large-Jump warnings remain recorded. This gate does not yet contain
  the dynamic sixteen-row K/V append and is not a complete S16 layer or a
  24-layer qualification.
- Localized the first full-layer blocker to the dynamic C4096 H2 KV resident
  bridge. The cause was a duplicate Scatter/Gather VA epoch; NOPing only the
  Gather ACTVA/ALLOCBG makes all four positions execute at approximately
  `0.99999995` cosine with non-target rows byte-exact and SSA 102/102. The
  complete full-C4096/B16 same-OM attention join remains fail-closed.
- Independently passed the bounded synthetic
  `dual-K/V dynamic append→C256 causal-tail attention` gate. The OM has 21 user
  inputs, one public Report, zero public intermediates and a private Neg→Neg
  materialization seam before its real QK/AV consumers. libinstsim reaches
  cosine `0.9966713753`, maximum absolute error `0.0073841021`, no deadloop and
  event SSA `2568/2568`; no-update and no-sentinel negative controls are both
  worse than the reference. OM and qualification SHA256 are
  `90f757be0f2771eae1b1f4108279f1337f94e137f48746f05b15c2600c7ca35d` and
  `1c82512d6246e95a147cf550996817722cb9ffaedea76b710fe4029906f783e8`.
  Its qualification explicitly records `synthetic_domain=true`,
  `real_model_activation_calibration=false`, and
  `held_out_real_snapshot=false`; full-C4096/B16, single-layer, all-24-layer
  and production readiness remain false. Real activation calibration plus the
  full-C4096 boundary join is now the first blocker; S32/S128 have not started.
- Compiled the same bounded C256 graph with three content-bound real-model
  calibration rows and executed three calibration samples plus one isolated
  held-out sample. All four executions finish but fail numeric qualification:
  cosine is `0.902962`, `0.935589`, `0.930731`, and `0.912596`. The executable
  OM is `70f15965725b...3327362`; the independently audited execution
  qualification is `4c944cfb2f...c0c7c`. Evidence completeness is true while
  every owner-numeric, full-C4096, single-layer, all-24-layer, release and
  production readiness flag remains false.
- Narrowed the real C256 first bad boundary without over-attribution. Physical
  layout checks reject NCHW/head-query reinterpretation, W4 and NC1HWC0; an
  independent terminal Neg→Neg variant is byte-identical to the original
  score and remains at cosine `-0.070998`. The first proven bad value is the
  materialised scaled panel-0 score before softmax, not yet a specific MatMul
  or K-quantisation cause.
- Extended the serialized post-Gather bisection with one green and one red
  boundary: the full packed-panel terminal reaches cosine `0.9999994531`, but
  the K-half Crop terminal reaches only `-0.0126486001` with maximum error
  `265.21875`. The physical dataflow simultaneously changes from Gather-FP32
  to Gather-S16/Crop-S16, so the first bad interval is recorded as
  `Gather private-S16 materialisation → K-half Crop`, not as a proven Crop
  root cause. The gate stops `key_panel0`, raw QK, S32 and S128.
- Characterized and independently audited the layer-0 full-C4096 boundary
  join. Main OM `4717e207...d048` closes event SSA `39685/39685`; K/V cosine is
  `0.999958`/`0.999910`, but `next_hidden` is only `0.956954`. Diagnostic OM
  `ffe6da00...793f` isolates attention at `0.995993`; the tail on that hardware
  attention reaches `0.999496`, proving attention error amplification rather
  than a broken private tail seam. The main physical ABI is `V0/K1/H2`, not
  `K0/V1/H2`; no qualification was issued and S32/S128 remain not started.
- Materialized and closed-set audited the four-sample fulljoin reference
  dataset: manifest `b93cfbae...f044`, 134 files/113,855,374 bytes, 21
  three-row calibration image lists with no held-out row, and CPU/ORT minimum
  full-layer cosine `0.999999999998609`. Only dataset readiness is true; owner
  ATC/numeric and every upper readiness flag remain false.
- Made opcode 6 publication transactional: drain and validate every scatter
  record, invalidate every source, convert, and flush every destination before
  ACK. A flush failure terminates the executor instead of continuing with
  potentially incoherent resident cache state.
- Upgraded the strict-S1 release anchor to a dual-route v4 contract: the
  position-zero bootstrap OM, steady canonical decode OM, actual head OM,
  embedding, their descriptors, imported protocol runner and executor are
  independently bound. Token-exact evidence hashes exact little-endian uint32
  token-ID sequences and needs no tokenizer identity. With an activation
  manifest, startup rehashes this complete live route and every registered wide
  OM immediately before process spawn, including when no wide handler exists;
  documentation explicitly requires a trusted read-only deployment tree and
  records the residual path-open race instead of claiming inherited-fd safety.
- Made resident snapshot restore validate every range before mutation and flush
  every cached destination before ACK. Any native or host restore failure now
  poisons and tears down the complete resident session.

- Initial open-source pipeline from pinned MiniCPM5-1B checkpoint to real-weight
  layer ONNX, packed 24-layer prefill/decode ONNX, external ATC compilation and
  reproducible three-handle release manifests.
- Captures the accepted Hi3403 ctx1024 qualification without redistributing
  weights, proprietary SDK components or board binaries.
- Documents the `runtime-capture.v1` lineage step required between each
  libinstsim/Hi3403 execution and strict transformer/head scoring, including
  same-position hidden and canonical zero-residual binding for the head.
