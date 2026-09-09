# Connecting a MiniCPM5 service to OpenClaw: a user's guide

[中文](OPENCLAW_USAGE.zh-CN.md)

This guide is for people who already have OpenClaw installed and want to talk
to a local MiniCPM5 service. The main path is text-only, which is both safer
and more stable; tool calling is kept separate as an experimental feature.

## First, work out which kind of bundle you have

The currently published `pico-minicpm5 v0.1.0` is the `ctx1024` three-handle
build. It is below the 4096-token context floor OpenClaw requires of a local
model, and the bundle does not yet ship the OpenAI service,
`chat_template.jinja` or a releasable JSONL runner. Therefore:

- `v0.1.0/ctx1024` remains usable through the bundle's own `chat.sh`;
- `v0.1.0/ctx1024` cannot be configured as an OpenClaw provider;
- the OpenClaw steps here apply to an already-deployed compatible service —
  the current C4096 split-runner development preview, or a later bundle
  explicitly marked OpenClaw-ready;
- if your bundle is missing anything in "Files a deployed service needs"
  below, stop. Do not substitute another context or another runner.

> As of writing, no public GitHub Release carries an OpenClaw-ready asset an
> ordinary user can download. This document is a usage guide for an
> already-deployed service and a contract for future releases — not an
> installable promise about today's `v0.1.0`. Without an operator-supplied,
> SHA-bound preview bundle, keep using `chat.sh` and wait for a proper
> release.

Current compatibility:

| Path | Status | Notes |
|---|---|---|
| `ctx1024` three handles + `chat.sh` | released | Native text chat, without OpenClaw. |
| C4096 split-runner + OpenAI-compatible service + OpenClaw text mode | development preview | The JSONL handoff exists and is explicit, but the runner is still marked `production_ready: false`. |
| C8192 native OM + OpenAI service + OpenClaw text/Agent | **closed (2026-08-27, on the board)** | native OM → JSONL runner → `/v1/chat/completions` (non-stream, SSE, and an HTTP-level tool round-trip) → OpenClaw 2026.7.1 `infer` (verbatim `pong`) and `agent --local` (a real Chinese answer), the whole chain passing on the board. The contract timeout must be 1800 s. |
| C16384 native OM + OpenAI service + OpenClaw text/Agent | **closed (2026-08-27, on the board)** | The same chain passes the same gate set on the `RELEASED_BOARD_VERIFIED` ctx16384 decode OM. Acceptance record: `release/contexts/ctx16384.qualification.json` (overall PASS, 2026-08-19 probrenorm build; tail position 16383 covered by both runners, libinstsim's independent recomputation bit-identical to the board triple; donor zero-extension calibration recorded as non-blocking). |
| Official Hugging Face MiniCPM5-1B + host OpenClaw tool calling | verified | A real tool execution, result feedback and final answer have been closed end to end — but this is not Hi3403 native-OM evidence. |
| OpenClaw running on Hi3403 + host HF backend | experimental | Tool-call recognition, one built-in tool execution and result feedback have all been seen; `ENOMEM` and repeated tool loops block the final closure. |
| Hi3403 native OM + OpenClaw tool calling | not attempted | There is no native-OM tool-calling qualification evidence. |

## Topology

Bind the model service to loopback only:

```text
OpenClaw
   │ OpenAI-compatible HTTP, 127.0.0.1:8000/v1
   ▼
pico_minicpm5_openai_service.py
   │ pico.minicpm5.runner.v1 JSONL
   ▼
Hi3403 native runner
   │ resident handles
   ▼
the OM set bound by the runner manifest
```

The current C4096 JSONL development path uses several split OM files. The
published `ctx1024` three-handle `prefill.om + decode.om + head_flat.om` does
not implement this JSONL interface and cannot be dropped into this topology.

OpenClaw and the service can run on the same Hi3403. OpenClaw can also run on
a PC and reach the board's service through an SSH tunnel — see "Across two
machines" below.

The service has no HTTP authentication. Do not bind it to a public or LAN
address, and do not change `--host` to `0.0.0.0`.

## Prerequisites

### OpenClaw

Confirm OpenClaw is installed:

```bash
openclaw --version
```

The versions that have been verified:

- host full tool closure: `OpenClaw 2026.6.1 (2e08f0f)`;
- Linux ARM64 config generator pinned to OpenClaw `2026.7.1`, Node.js
  `24.15.0`.

Different OpenClaw versions handle tool configuration and meta-tools
differently. For text mode, prefer the version the bundle pins; do not upgrade
to an unknown version and carry the old qualification conclusions forward.

### Files a deployed service needs

Taking `/opt/pico-minicpm5` as the example, an OpenClaw-ready bundle should
provide at least:

```text
/opt/pico-minicpm5/
├── assets/
│   ├── tokenizer.json
│   └── chat_template.jinja
├── service/
│   ├── pico_minicpm5_openai_service.py
│   └── pico_openclaw_minicpm5_config.py
├── models/
│   └── the complete OM set listed by the native runner manifest
├── bin/
│   └── pico_persistent_acl_executor
└── runtime/
    ├── the native JSONL runner
    └── config or manifest matching that OM combination
```

Check before running:

```bash
PICO_HOME=/opt/pico-minicpm5

test -x "$PICO_HOME/venv/bin/python"
test -f "$PICO_HOME/assets/tokenizer.json"
test -f "$PICO_HOME/assets/chat_template.jinja"
test -f "$PICO_HOME/service/pico_minicpm5_openai_service.py"
test -f "$PICO_HOME/service/pico_openclaw_minicpm5_config.py"
test -d "$PICO_HOME/models"
test -d "$PICO_HOME/runtime"
```

An OpenClaw-ready bundle must carry `SHA256SUMS` or an equivalent per-file
hash manifest. If neither is present, stop the deployment. With `SHA256SUMS`,
run this at the bundle root:

```bash
sha256sum -c SHA256SUMS
```

The service's Python environment needs at least `tokenizers` and `jinja2`:

```bash
/opt/pico-minicpm5/venv/bin/python -c \
  'import jinja2, tokenizers; print("Python dependencies: OK")'
```

## Step by step, with the service already running

This section assumes the MiniCPM5 service is running on `127.0.0.1:8000`. If
it is not started yet, read "Appendix for service deployers" first.

OpenClaw injects a system prompt and agent context, so the first Hi3403
prefill can be markedly slower than an ordinary short exchange. The preview
contract below uses a 3600-second timeout throughout. A real release should
take its numbers from clean-board measurement and the release manifest, and
should not promise "done within five minutes".

### 1. Check service health

```bash
SERVICE_ROOT=http://127.0.0.1:8000

curl -fsS --connect-timeout 5 --max-time 10 \
  "$SERVICE_ROOT/healthz" | python3 -m json.tool
```

A normal response looks like:

```json
{
  "status": "ok",
  "model": "minicpm5-1b",
  "busy": false,
  "supportsTools": false,
  "context_window": 8192
}
```

Four things to check:

1. `status` must be `ok`;
2. `model` must be `minicpm5-1b`;
3. on first use `busy` should be `false`;
4. `context_window` must equal the real OM/runner context contract, and be at
   least 4096.

Then check the model list:

```bash
curl -fsS --connect-timeout 5 --max-time 10 \
  "$SERVICE_ROOT/v1/models" | python3 -m json.tool
```

The returned `data` should contain the model ID `minicpm5-1b`.

Note: `/healthz` reports only the service's own in-memory state. It does not
probe the runner and does not prove the runner subprocess is still alive. Only
the direct chat completion in the next step proves service and runner
completed a protocol round-trip. To prove further that the intended Hi3403 OM
is loaded, you must have verified the SHA-bound deployment manifest, runner
config, every OM and the executor before startup; the service's health
response and ordinary logs do not supply that proof.

### 2. Call the model directly, once

Before involving OpenClaw, make the smallest possible request without it:

```bash
curl -fsS --connect-timeout 5 --max-time 3600 \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minicpm5-1b",
    "messages": [
      {"role": "user", "content": "Reply exactly: pong"}
    ],
    "temperature": 0,
    "stream": false,
    "max_tokens": 8
  }' \
  "$SERVICE_ROOT/v1/chat/completions" | python3 -m json.tool
```

The model ID in the request is `minicpm5-1b`. A successful response should
satisfy:

- HTTP status 200;
- `object` is `chat.completion`;
- `choices[0].message.role` is `assistant`;
- `choices[0].message.content` contains `pong`;
- `choices[0].finish_reason` is `stop` or `length`.

The service only supports deterministic generation; `temperature` must be `0`.

### 3. Create an isolated OpenClaw profile

Do not overwrite an existing `~/.openclaw/openclaw.json`. This guide uses a
separate profile, `pico-minicpm`, whose config and sessions live in
`~/.openclaw-pico-minicpm`.

```bash
PROFILE=pico-minicpm
PROFILE_DIR="$HOME/.openclaw-$PROFILE"
PICO_HOME=/opt/pico-minicpm5

mkdir -p "$PROFILE_DIR"
chmod 700 "$PROFILE_DIR"
```

Read the real context from the service:

```bash
CONTEXT_WINDOW="$(curl -fsS http://127.0.0.1:8000/healthz | python3 -c 'import json,sys; print(json.load(sys.stdin)["context_window"])')"
```

Generate the default text-only configuration:

```bash
"$PICO_HOME/venv/bin/python" \
  "$PICO_HOME/service/pico_openclaw_minicpm5_config.py" \
  --context-window "$CONTEXT_WINDOW" \
  --max-tokens 128 \
  --port 8000 \
  --timeout-seconds 3600 \
  --config-out "$PROFILE_DIR/openclaw.json" \
  --manifest-out "$PROFILE_DIR/pico-minicpm5.manifest.json" \
  >/dev/null
```

The rules that matter:

- `--context-window` must come from the running service, not from the
  architecture ceiling on the Hugging Face model card;
- `--max-tokens` must not exceed the native runner's generation limit; the
  current preview contract usually uses 128;
- `--port` must match the service port;
- ordinary users should not add `--supports-tools`.

Confirm OpenClaw is seeing the isolated configuration:

```bash
openclaw --profile "$PROFILE" config file
```

The expected path is:

```text
~/.openclaw-pico-minicpm/openclaw.json
```

Validate the configuration:

```bash
openclaw --profile "$PROFILE" config validate --json
openclaw --profile "$PROFILE" models list \
  --provider pico-minicpm --json
```

`config validate` should report a valid configuration, and `models list`
should show the full model reference:

```text
pico-minicpm/minicpm5-1b
```

`models list` only proves OpenClaw read the configuration. It is not a
substitute for the HTTP health checks above.

### 4. Run the first OpenClaw agent turn

The first run needs no Gateway; use embedded/local mode directly:

```bash
openclaw --profile "$PROFILE" agent --local \
  --session-id pico-minicpm5-first-run \
  --model pico-minicpm/minicpm5-1b \
  --message '你好，请用一句话介绍你自己。' \
  --thinking off \
  --timeout 3600 \
  --json
```

Success criteria:

- exit code 0;
- no provider, timeout or context errors in the JSON;
- the final reply comes from `pico-minicpm/minicpm5-1b`;
- the service's `/healthz` returns to `busy: false` after the request.

To continue the same conversation, reuse the same `--session-id`:

```bash
openclaw --profile "$PROFILE" agent --local \
  --session-id pico-minicpm5-first-run \
  --model pico-minicpm/minicpm5-1b \
  --message '把上一句话缩短一半。' \
  --thinking off \
  --timeout 3600 \
  --json
```

For a fresh conversation, use a new session ID. Do not work around an
over-long session by raising `contextWindow`: that value is bounded by the
OM's physical KV cache.

Once the command-line agent works, the local interactive terminal is also
available:

```bash
openclaw --profile "$PROFILE" chat --local \
  --session pico-minicpm5-tui \
  --thinking off
```

The interactive terminal is only a different way to drive the same provider
and the same single-concurrency native service.

### 5. Optional: one raw inference

If you only want to verify the provider without an agent session:

```bash
openclaw --profile "$PROFILE" infer model run --local \
  --model pico-minicpm/minicpm5-1b \
  --prompt 'Reply exactly: pong' \
  --json
```

## Using the Gateway

Pass the `agent --local` gate above before enabling the Gateway.

Terminal A:

```bash
PROFILE=pico-minicpm

openclaw --profile "$PROFILE" gateway run \
  --bind loopback \
  --port 18789
```

Terminal B:

```bash
PROFILE=pico-minicpm

openclaw --profile "$PROFILE" health --json
openclaw --profile "$PROFILE" gateway health --json

openclaw --profile "$PROFILE" agent \
  --session-id pico-minicpm5-gateway \
  --model pico-minicpm/minicpm5-1b \
  --message '只回复 PICO_GATEWAY_OK' \
  --thinking off \
  --timeout 3600 \
  --json
```

`openclaw agent` without `--local` runs through the Gateway. The Gateway and
the agent must use the same `--profile`.

The full release gate from Gateway to Hi3403 native OM is still being filled
in, so preview builds should treat local mode as the primary acceptance path.

## Across two machines: OpenClaw on a PC, service on the Hi3403

The service keeps listening only on the board's `127.0.0.1:8000`. On the PC
running OpenClaw, open an SSH tunnel:

```bash
ssh -o ExitOnForwardFailure=yes -N \
  -L 127.0.0.1:18080:127.0.0.1:8000 \
  BOARD_USER@BOARD_IP
```

Leave that terminal running. In another terminal on the PC:

```bash
curl -fsS http://127.0.0.1:18080/healthz | python3 -m json.tool
```

Then generate the OpenClaw profile on the PC with the port changed to 18080.
The config generator must come from the same SHA-bound preview bundle; put it
at a controlled local path and check it exists first:

```bash
PROFILE=pico-minicpm-remote
PROFILE_DIR="$HOME/.openclaw-$PROFILE"
GENERATOR="$HOME/.local/share/pico-minicpm5/pico_openclaw_minicpm5_config.py"
CONTEXT_WINDOW="$(curl -fsS http://127.0.0.1:18080/healthz | python3 -c 'import json,sys; print(json.load(sys.stdin)["context_window"])')"

mkdir -p "$PROFILE_DIR"
chmod 700 "$PROFILE_DIR"
test -f "$GENERATOR"

python3 "$GENERATOR" \
  --context-window "$CONTEXT_WINDOW" \
  --max-tokens 128 \
  --port 18080 \
  --timeout-seconds 3600 \
  --config-out "$PROFILE_DIR/openclaw.json" \
  --manifest-out "$PROFILE_DIR/pico-minicpm5.manifest.json" \
  >/dev/null
```

All later OpenClaw commands then use `--profile pico-minicpm-remote`.

Important: tools execute on the machine OpenClaw runs on. With OpenClaw on a
PC, tools will not automatically run on the Hi3403 board.

## Experimental: tool calling

Ordinary users should not enable tool calling yet. `release_tool_ready` is
still false, and this guide deliberately withholds copy-pasteable tool-enable
commands, `exec` examples and permissive tool profiles. This can only open up
once a release manifest declares the tool gate passed and, at the same time,
supplies a precise allowlist, an approval policy, a sandbox, a working
directory restriction and negative tests.

At the implementation level the service and the OpenClaw configuration each
have their own tool opt-in, and a release script must generate the two
together. If OpenClaw enables tools and the service does not, the service
returns `tools_not_supported`; the other way round, OpenClaw keeps issuing
ordinary text requests and gains no tool capability by itself.

What is experimentally established today:

- the official Hugging Face MiniCPM5-1B has completed a real `exec` tool
  call, result feedback and an exact final answer on a host;
- that host evidence is not Hi3403 native-OM tool qualification;
- OpenClaw 2026.7.1 running on the Hi3403 against a host HF backend can
  recognise tool calls and has completed a built-in tool execution with result
  feedback — this is not native-OM evidence either;
- but the `exec` subprocess has failed with `ENOMEM`, and the minimal
  meta-tool path has looped on repeated calls until the context overflowed;
- the native-OM text/agent closure passed on the board on 2026-08-27 for both
  ctx8192 and ctx16384 (see the table above). The service-level tool
  round-trip — the model emitting a `calculate` call, the result fed back, an
  exact final answer — is verified over direct HTTP on both tiers;
- OpenClaw's own tool loop has also closed once on the board, on 2026-08-27:
  given the English imperative "Call the session_status tool now.", the model
  emitted a `session_status` call, OpenClaw executed the built-in tool, the
  result was fed back, and the model closed with a summary. **That path is
  sensitive to phrasing**: the equivalent Chinese instruction
  (「请调用 session_status 工具」) makes the model echo it verbatim without
  emitting a call, and echo-style prompts (「只回复 X」) trigger `NO_REPLY`.
  The tool loop works but is not robust, and official documentation should not
  advertise it as converged.

The generator's tool configuration disables `strictMessageKeys` so that
`assistant.tool_calls` and `tool.tool_call_id` survive. Note also that the
sandbox is currently off in the board configuration: exposing `exec` to
untrusted input would let the model run commands on whichever machine OpenClaw
is on, which is a serious risk.

So production use should stay on text mode. If you genuinely need agent tool
capability and your preview bundle really does contain a qualified native
`agent.sh`, prefer that path on the board today. The public `v0.1.0` contains
only `chat.sh`; do not assume an `agent.sh` is present.

## Appendix for service deployers: current C4096 development-preview commands

This section is not the `v0.1.0` user path. Use it only with a SHA-bound
C4096 split-runner preview bundle in hand.

The known shape of the native JSONL handoff is below. Replace
`REPLACE_WITH_SHA_BOUND_RUN_DIR` with the actual directory name from the
preview bundle's deployment manifest; never guess a candidate from directory
timestamps or file sizes.

```bash
export PICO_HOME=/opt/pico-minicpm5
export PICO_RUN="/opt/pico-minicpm5/split-runner-smoke/REPLACE_WITH_SHA_BOUND_RUN_DIR"
export PICO_PORT=8000

test -x "$PICO_HOME/venv/bin/python"
test -f "$PICO_RUN/bin/pico_minicpm5_split_board_runner.py"
test -f "$PICO_RUN/minicpm5_split_runner.candidate.json"
test -x "$PICO_RUN/bin/pico_persistent_acl_executor"

"$PICO_HOME/venv/bin/python" \
  "$PICO_RUN/bin/pico_minicpm5_split_board_runner.py" \
  --config "$PICO_RUN/minicpm5_split_runner.candidate.json" \
  --check-config

"$PICO_HOME/venv/bin/python" -u \
  "$PICO_HOME/service/pico_minicpm5_openai_service.py" \
  --tokenizer-json "$PICO_HOME/assets/tokenizer.json" \
  --chat-template "$PICO_HOME/assets/chat_template.jinja" \
  --context-window 4096 \
  --max-tokens 128 \
  --host 127.0.0.1 \
  --port "$PICO_PORT" \
  --runner-command \
    "$PICO_HOME/venv/bin/python" -u \
    "$PICO_RUN/bin/pico_minicpm5_split_board_runner.py" \
    --config "$PICO_RUN/minicpm5_split_runner.candidate.json" \
    --serve-jsonl \
    --persistent-executor "$PICO_RUN/bin/pico_persistent_acl_executor"
```

Notes:

- `--runner-command` must be the service's last argument; everything after it
  belongs to the native runner;
- the current user contract forbids tool mode. If a future release script
  enables the tool opt-in, it must sit before `--runner-command`;
- the context and max-new contracts of service, runner and OM must agree;
- this split-runner configuration is still marked `production_ready: false`
  and suits development verification only;
- without a bundle manifest and SHA binding, do not dress it up as a
  production service.

The service runs in the foreground; stop it with `Ctrl-C`. A real deployment
can hand it to systemd or another supervisor later, but keep the foreground
logs until the health gates pass.

## Troubleshooting

| Symptom | Cause | What to do |
|---|---|---|
| `connection refused` | The service is not running, the port is wrong, or you are still using the target machine's `127.0.0.1` from another machine | Check `/healthz` first; use an SSH tunnel across machines. |
| `/healthz` is fine but OpenClaw fails | The OpenClaw profile did not load, or the provider config is wrong | Check `openclaw --profile ... config file` and `config validate --json`. |
| HTTP 404 `model_not_found` | The OpenAI request used the wrong model ID | The HTTP API uses `minicpm5-1b`; OpenClaw uses `pico-minicpm/minicpm5-1b`. |
| HTTP 400 `unsupported_temperature` | The request set a non-zero temperature | OpenAI requests must use `temperature: 0`. `--thinking off` in OpenClaw commands turns off reasoning requests and is a separate setting. |
| HTTP 400 `context_length_exceeded` | Session plus generation exceeds the real KV cache | Start a new session, shorten the input or reduce `max_tokens`; do not inflate the context. |
| HTTP 400 `tools_not_supported` | OpenClaw declared tool capability but the service has no `--enable-tools` | Go back to text mode, or turn on both switches in a controlled experiment. |
| HTTP 429 `server_busy` | The native service has one inference slot | Wait for the current request; do not raise OpenClaw's concurrency. |
| HTTP 502 `runner_protocol_error` | The runner exited, the JSONL did not match, or the model produced invalid tool XML | Check service and runner stderr, and confirm bundle/manifest agreement. |
| `context_window must be at least 4096` | Trying to attach a ctx1024 release to OpenClaw | Use `chat.sh`, or move to a proper C4096/C8192 OpenClaw-ready bundle. |
| The agent calls tools repeatedly until overflow | The 1B model and OpenClaw's meta-tool path have not converged | Disable tools and start a new session; a release must not accept this path. |
| Node/V8 `ENOMEM` | The board's OpenClaw subprocess is out of resources | Disable OpenClaw tools and use the native `agent.sh`, or run OpenClaw on a host with more resources. |
| `models list` shows available but requests fail | That command only reads configuration and proves nothing about reachability | Trust `/healthz`, `/v1/models` and a direct chat completion. |

## How to prove which model and which OM you are using

Keep at least the following:

1. `openclaw --version` output;
2. the path from `openclaw --profile ... config file`;
3. the `/healthz` and `/v1/models` responses;
4. the context, max tokens and base URL from the provider configuration;
5. the deployment manifest, runner config, every OM and the executor SHA256,
   verified before startup;
6. the executor SHA256 and the release manifest;
7. one direct HTTP response and one `agent --local` response.

The model name in an OpenAI response proves nothing about which OM is loaded
underneath. Only run logs, manifest and hashes agreeing with each other
establish the native backend's identity.

## Stopping, resetting and rolling back

Stop a foreground Gateway or service with `Ctrl-C`.

Because this guide uses a separate profile, your original OpenClaw
configuration is never overwritten. To disable the MiniCPM profile
temporarily, rename the directory:

```bash
mv "$HOME/.openclaw-pico-minicpm" \
   "$HOME/.openclaw-pico-minicpm.disabled"
```

Do not simply delete the directory; it may hold sessions and diagnostics.
After upgrading OpenClaw, the service, the runner or the OM, re-run all four
layers of gates in this guide: health check, direct HTTP, local agent, and
Gateway.

## Release-readiness checklist

A bundle may only claim "install OpenClaw and it works" once all of these
hold:

- [ ] the real context is at least 4096 and agrees exactly across OM, runner
      and config;
- [ ] the bundle contains the tokenizer, chat template, OpenAI service, config
      generator and a production-ready JSONL runner;
- [ ] every runtime file has a SHA256 manifest;
- [ ] clean-board `/healthz`, `/v1/models` and a direct chat completion pass;
- [ ] `config validate` and `agent --local` pass on an isolated OpenClaw
      profile;
- [ ] the Gateway path passes;
- [ ] multi-turn sessions and cache isolation pass;
- [ ] if tool mode is advertised at all, it separately passes real native-OM
      tool execution, result feedback, stop convergence and resource gates;
- [ ] security documentation states that the service listens on loopback only,
      and that tool execution location and sandbox policy are auditable.

Until then this document should remain a usage guide for a deployed service
and a preview integration — not a description of `v0.1.0` as an OpenClaw-ready
release.
