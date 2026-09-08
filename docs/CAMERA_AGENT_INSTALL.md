# Camera agent: installation, verification and board dry-run

[中文](CAMERA_AGENT_INSTALL.zh-CN.md) · English

This is a development delivery of the LiteLM-M / MiniCPM5-1B camera finetune,
not a stock model package. Publication is still being prepared; see the
[camera README](../README.md) for the complete test status. File integrity,
successful execution, numerical accuracy, verbatim output agreement, tool-schema
validity and action safety are separate checks. The app never executes camera
actions.

The five model/evidence bundles do not include the app checkout, Python,
executor or SDK. You need the matching source version and an existing compatible
environment on the target board. The source checkout already tracks the
commercial-SDK executor used in this test campaign under `app/bin/`; the commands
below verify its SHA before using it. SDK libraries remain user-supplied.
Do not use the stock `chat.sh` to select a stock model automatically.
Run the commands below in order in the same POSIX shell. `set -eu` stops on
download, checkout or checksum failures. Do not ignore a failed exit status or
skip directly to later steps.

## 1. Download and verify the complete delivery on a host

The planned tag is `camera-agent-20260906-r1`. Until the Release is actually
published, the download command is expected to fail; do not substitute an older
stock tag. Once published, this tag will identify the delivery commit on
`camera_agent`.

```sh
set -eu
CAMERA_RELEASE_TAG=camera-agent-20260906-r1
CAMERA_WORK="$(pwd)/camera-agent-delivery"
mkdir "$CAMERA_WORK"
cd "$CAMERA_WORK"

git clone --branch "$CAMERA_RELEASE_TAG" --single-branch \
  https://github.com/GitBubble/pico-minicpm5.git app-source
git -C app-source rev-parse HEAD

mkdir downloads payload
gh release download "$CAMERA_RELEASE_TAG" --repo GitBubble/pico-minicpm5 \
  --dir downloads --pattern 'camera-agent-*.tar' --pattern SHA256SUMS
cd downloads
sha256sum -c SHA256SUMS
cd ..

tar -xf downloads/camera-agent-common.tar -C payload
tar -xf downloads/camera-agent-decode-ctx8192.tar -C payload
tar -xf downloads/camera-agent-decode-ctx10240.tar -C payload
tar -xf downloads/camera-agent-decode-ctx16384.tar -C payload
tar -xf downloads/camera-agent-evidence.tar -C payload
python3 payload/validate_manifest.py --manifest payload/manifest.json --check-only
```

On macOS, replace `sha256sum -c SHA256SUMS` with
`shasum -a 256 -c SHA256SUMS`. `gh` is used only for downloading; no browser
interaction is required. Models and shared assets total more than 3 GB.
Keeping both the uncompressed tar files and the extracted tree requires roughly
that much additional space. Complete the full verification on a host with
sufficient disk space first.

`--check-only` accepts honestly reported results that do not meet the quality
gate. It checks file and report contracts only: it neither runs inference nor
independently recomputes raw logits. Omit this option to require all three
configurations to pass the v3 release gate (ONE independently raw-audited
target-board capture per configuration; at least 362 of that capture's 365
forced top-1 decisions agree with the HF CPU FP32 golden; cosines and free-text
exactness are report-only). An honestly delivered unqualified result must cause
that command to fail. Do not bypass it by editing `qualified`, the per-context
`forced_top1_agreement_count`, `capture_board`, `capture_boot_id`, the golden or
SHA values, and do not remove or re-word the gate's
`single_capture_sampling_caveat` block — the validator refuses a manifest
without it, verbatim.

**Read the caveat before you quote a count.** The target board is characterized
non-deterministic (see the known issue in the delivery evidence). One capture
per context is the 2026-09-08 user ruling, so each configuration's
`forced_top1_agreement_count` is **one sample** of a device whose per-step
decisions vary between runs, not a reproducible number. The validator prints
the caveat block alongside every verdict.

Read `payload/evidence/OUTPUT_COMPARISON.md` to inspect all 11 original inputs,
the CPU golden and free-running OM outputs from all three configurations.
XML is preserved verbatim, without repairs. Complete raw logits are retained
as separate evidence. Public `provenance.json` files provide only their
SHA/byte-count references, not those large raw files.

## 2. Deploy only the selected context to the board

The complete payload contains:

```text
payload/
  shared/{prefill.om,head_flat.om,token_embedding.f16.bin,tokenizer.json,chat_template.jinja,assets.json}
  models/ctx8192/decode.om
  models/ctx10240/decode.om
  models/ctx16384/decode.om
  evidence/ctxC/{comparison.json,independent-audit.json,provenance.json,conversion.json,artifact-paths.json}
  evidence/OUTPUT_COMPARISON.md
  manifest.json
  cpu_short_prompt_golden.json
  validate_manifest.py
  validation.json
```

A board with limited storage needs only `app-source/`, `payload/shared/`, the
selected `payload/models/ctxC/` and `payload/evidence/ctxC/`, with the directory
structure preserved. A single-context deployment cannot satisfy the release
manifest check, which requires files for all three contexts. However, deployment
admission in the next section verifies the seven selected artifact roles.
Only one decode is loaded at a time, together with the same prefill1024 and
head; the three decode models are not loaded simultaneously.

The **v3 qualification campaign** (one capture per context, 2026-09-08) runs on
the target board **Orange Pi AI Fly (Hi3403 / SS928V100, kernel `6.6.86-hi3403`,
Pegasus community runtime)**, machine_id `a3855d88…`, hostname `orangepiaifly`,
device-tree model `Orange Pi Ai Fly eMMC`. The release evidence and the
validator's target-board pin refer to that board only; results on other boards,
kernels or runtimes are not qualified by it.

*Historical (2026-09-06, superseded as qualification evidence):* the earlier
strict11 captures ran on EulerPi-A / SS928V100 / Linux 4.19.90 with the
commercial SDK. Those captures are kept as cross-board reference reads only
(357/365 and 360/365 under the v2 count) and are never release evidence.

Python 3.10+ and compatible `tokenizers`, Jinja2 and MarkupSafe packages are
required; both campaigns used tokenizers 0.23.1 and Jinja2 3.1.6. Preinstall
packages matching the board's Python ABI and glibc. Running this CLI does not
require PyTorch, Transformers, ONNX or ATC.

Run the following on the board. `app-source/` and `payload/` are the directories
already copied there. Replace the two library-directory placeholders with
existing paths on the board. The executor defaults to the tested file in the
checkout. These instructions do not install, remove or overwrite drivers or SDKs.

```sh
set -eu
CAMERA_APP="$(pwd)/app-source"
CAMERA_DEPLOYMENT="$(pwd)/payload"
CAMERA_PYTHON=python3
CAMERA_CONTEXT=8192
CAMERA_EXECUTOR="$CAMERA_APP/app/bin/pico_persistent_acl_executor.aarch64"
CAMERA_SVP_LIB_DIR='/absolute/path/to/existing/svp_npu'
CAMERA_BASE_LIB_DIR='/absolute/path/to/existing/base-library-directory'

"$CAMERA_PYTHON" -c 'import sys,tokenizers,jinja2; assert sys.version_info >= (3,10); print(tokenizers.__version__,jinja2.__version__)'
test -c /dev/svp_npu
test -x "$CAMERA_EXECUTOR"
test -r "$CAMERA_SVP_LIB_DIR/libsvp_acl.so"
test -r "$CAMERA_SVP_LIB_DIR/libsvp_aicpu.so"
test -r "$CAMERA_SVP_LIB_DIR/libprotobuf-c.so.1"
test -r "$CAMERA_BASE_LIB_DIR/libsecurec.so"
printf '%s  %s\n' \
  cef4edb2ca71a3fd3b2f7ef9612d8090fb25fe95a19c465cd312383cf76a0374 \
  "$CAMERA_EXECUTOR" | sha256sum -c -
```

`cef4…` identifies the tested executor; do not silently replace it. If you need
to build your own, see the [executor build instructions](EXECUTOR_BUILD.md).
A new binary identity requires fresh validation and does not inherit this
campaign's qualification. If Python packages are stored in a separate directory,
set `PYTHONPATH` before checking imports; this environment value is also sealed.
`test -c` proves only that the device node exists. Separately ensure exclusive
NPU access and sufficient MMZ memory: no vision worker, other inference session
or system service may compete for the device. The camera CLI does not acquire
the lab's shared lock, automatically stop other tasks or verify MMZ recovery.

## 3. Seal the actual deployment on the board

Use the delivered `artifact-paths.json`. Do not handwrite a mapping from a
custom-layout example or invent SHA values. The sealing command hashes files
only; it does not start the NPU. The manifest binds models, source code, executor,
four explicitly listed libraries and three environment variables. It is not
a complete inventory of all system dependencies. Reseal after changing the
machine, paths, context or environment.

```sh
CAMERA_SVP_LIB_DIR="$(realpath "$CAMERA_SVP_LIB_DIR")"
CAMERA_BASE_LIB_DIR="$(realpath "$CAMERA_BASE_LIB_DIR")"
export LD_LIBRARY_PATH="$CAMERA_BASE_LIB_DIR:$CAMERA_SVP_LIB_DIR"
unset LD_PRELOAD

mkdir "$CAMERA_DEPLOYMENT/local"
CAMERA_MANIFEST="$CAMERA_DEPLOYMENT/local/ctx${CAMERA_CONTEXT}-deployment.json"
"$CAMERA_PYTHON" "$CAMERA_APP/app/camera/seal_manifest.py" \
  --deployment-root "$CAMERA_DEPLOYMENT" \
  --context "$CAMERA_CONTEXT" --prefill-context 1024 \
  --artifact-paths "$CAMERA_DEPLOYMENT/evidence/ctx${CAMERA_CONTEXT}/artifact-paths.json" \
  --executor "$CAMERA_EXECUTOR" \
  --library "$CAMERA_SVP_LIB_DIR/libsvp_acl.so" \
  --library "$CAMERA_SVP_LIB_DIR/libsvp_aicpu.so" \
  --library "$CAMERA_SVP_LIB_DIR/libprotobuf-c.so.1" \
  --library "$CAMERA_BASE_LIB_DIR/libsecurec.so" \
  --output "$CAMERA_MANIFEST"

CAMERA_MANIFEST_SHA256="$("$CAMERA_PYTHON" -c \
  'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' \
  "$CAMERA_MANIFEST")"
```

The success status `SEALED_FILES_NOT_QUALIFICATION` does not mean accuracy has
passed. Existing manifests cannot be overwritten. Create `local/` only once;
do not repeat `mkdir` when switching to the next context. Deployment manifests
contain local paths, so do not upload them to public Git. Keep the source,
models, libraries and environment unchanged before proceeding.

## 4. Run real inference, with actions still in dry-run mode

```sh
"$CAMERA_PYTHON" "$CAMERA_APP/app/camera/camera_agent.py" \
  --manifest "$CAMERA_MANIFEST" --manifest-sha256 "$CAMERA_MANIFEST_SHA256" \
  --deployment-root "$CAMERA_DEPLOYMENT" --context "$CAMERA_CONTEXT" \
  --prompt '摄像头左转' --max-new-tokens 128
```

This uses native resident KV, decode, head and ARGMAX; it is not a Mock.
After the session closes and file-identity postflight checks pass, stdout
receives one JSON object; diagnostics go to stderr. `raw` contains the verbatim
text, IDs and finish reason. `parsed.status` is a separate XML/schema check,
and `dry_run.hardware_dispatches` is always 0. `REJECTED` does not mean the
model failed to generate. A valid schema does not establish correct user intent
or safe actions either.

Expect most of the eleven reference prompts to come back `REJECTED`: the
model's outputs are known not to match the 2026-09-04 tool contract shipped
with the app (10 of the 11 HF golden outputs already violate it), and
`REJECTED` is the safe, intended result of the fail-closed filter, not an OM
or deployment fault. Whether the outputs match the customer's training-time
tool contract is unknown; see the customer question in
`release/camera_agent/README.md`.

To switch to 10240 or 16384, change `CAMERA_CONTEXT`, prepare the corresponding
decode/evidence files, reset `CAMERA_MANIFEST`, and generate a new manifest/SHA.
The shared assets and prefill_context=1024 remain unchanged. This CLI has no
HTTP camera service, automatic tool loop or camera-hardware execution mode.

## Test scope

camera11 uses 822–826-token short prompts, not native 8K/10K/16K histories.
The strict reports separately cover free generation, full-vocabulary cosine
for all 365 original CPU forced-prefix decisions, and free decisions sharing
the same prefix. Different prefixes after divergence are not compared
numerically. Under release gate v3 only the 365 forced-prefix device top-1
decisions of the configuration's one audited capture are gated (at least 362
must agree with the golden greedy token); cosines and free-text exactness are
reported. That count is one sample of a board characterized non-deterministic,
not a reproducible number. A C−1 execution
check with synthetic nonzero KV does not establish real long-history accuracy.

The final delivery CLI smoke-test status will be recorded in the delivery
evidence after all three configurations have been audited and the CLI has
actually run. The tested strict-observer workflow is not a substitute for the
user CLI, nor does it claim that the published archives have already been
extracted or that Git clone has been performed on the board.
