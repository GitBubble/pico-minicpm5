# SPDX-License-Identifier: Apache-2.0
"""Identity-bound LiteLM-M camera inference; parsing is separate and dry-run only.

No camera driver, tool execution, output repair, or automatic second model turn
exists here. The existing merged runtime owns all native inference arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCHEMA = "pico.minicpm5.camera-deployment.v1"
MODEL_ID = "litelm-m-camera"
CHECKPOINT_SHA = "ccdd9b95fb16c6d880c165a0bcaf3899210db38dda396762b5b452fef648af8e"
CONTEXTS = (8192, 10240, 16384)
EOS = (1, 130073)
ROLES = ("decode", "prefill", "head", "embedding", "tokenizer", "chat_template")
ENV_KEYS = ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH")
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_object)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def record(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def checked_record(item, root=None):
    require(isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"},
            "file record fields")
    require(isinstance(item["path"], str) and item["path"], "file record path")
    path = Path(item["path"])
    require(".." not in path.parts, "file path traversal")
    if root is not None:
        require(not path.is_absolute(), "deployment artifact path must be relative")
        root = Path(root).resolve()
        path = (root / path).resolve()
        require(path.is_relative_to(root), "deployment artifact symlink escape")
    else:
        require(path.is_absolute(), "runtime record path must be absolute")
    require(type(item["bytes"]) is int and item["bytes"] > 0
            and isinstance(item["sha256"], str) and SHA_RE.fullmatch(item["sha256"]),
            "file record size/hash")
    actual = record(path)
    require((actual["bytes"], actual["sha256"]) == (item["bytes"], item["sha256"]),
            f"artifact identity drift: {path}")
    return actual


def source_paths():
    # Seal this facade and every sibling Python module the merged runtime can
    # import. No Python from another checkout or old dirty tree is accepted.
    return sorted([*PROJECT.glob("app/src/*.py"), *HERE.glob("*.py"),
                   HERE / "camera_contract.json",
                   PROJECT / "app/openclaw/src/openai_service.py",
                   PROJECT / "app/openclaw/src/merged_jsonl_runner.py"])


def environment():
    return {key: os.environ.get(key) for key in ENV_KEYS}


def create_manifest(root, context, prefill_context, paths, executor, libraries):
    """Seal explicit files; callers must first supply conversion_evidence JSON.

    This hashes files, including all three OMs. It never compiles or loads one.
    Source-checkpoint linkage is declared in the hash-pinned conversion evidence,
    not inferred from a filename or a stock runtime profile.
    """
    root = Path(root).resolve()
    artifacts = {}
    for role in (*ROLES, "conversion_evidence"):
        item = record(root / paths[role])
        item["path"] = str(Path(item["path"]).relative_to(root))
        artifacts[role] = item
    return {
        "schema": SCHEMA, "model_id": MODEL_ID, "checkpoint_sha256": CHECKPOINT_SHA,
        "context": context, "prefill_context": prefill_context,
        "artifacts": artifacts,
        "runtime": {"executor": record(executor),
                    "libraries": [record(path) for path in libraries],
                    "environment": environment(),
                    "sources": {str(path.relative_to(PROJECT)): record(path)["sha256"]
                                for path in source_paths()}},
    }


def admit_manifest(path, expected_sha, root, context):
    require(isinstance(expected_sha, str) and SHA_RE.fullmatch(expected_sha),
            "manifest SHA required")
    authority = record(path)
    require(authority["sha256"] == expected_sha, "manifest SHA drift")
    data = load_json(path)
    require(isinstance(data, dict) and set(data) == {
        "schema", "model_id", "checkpoint_sha256", "context", "prefill_context",
        "artifacts", "runtime"}, "camera manifest fields")
    require(data["schema"] == SCHEMA and data["model_id"] == MODEL_ID
            and data["checkpoint_sha256"] == CHECKPOINT_SHA, "camera model identity")
    require(type(context) is int and context in CONTEXTS
            and type(data["context"]) is int and data["context"] == context,
            "camera context mismatch")
    require(type(data["prefill_context"]) is int
            and data["prefill_context"] in (1024, *CONTEXTS)
            and data["prefill_context"] <= context, "prefill context mismatch")
    require(isinstance(data["artifacts"], dict)
            and set(data["artifacts"]) == {*ROLES, "conversion_evidence"},
            "three camera OMs and all assets must be explicit")
    artifacts = {role: checked_record(value, root)
                 for role, value in data["artifacts"].items()}
    evidence = load_json(artifacts["conversion_evidence"]["path"])
    require(isinstance(evidence, dict)
            and evidence.get("schema") == "pico.minicpm5.camera-conversion-binding.v1"
            and evidence.get("checkpoint_sha256") == CHECKPOINT_SHA
            and type(evidence.get("context")) is int and evidence.get("context") == context
            and type(evidence.get("prefill_context")) is int
            and evidence.get("prefill_context") == data["prefill_context"]
            and evidence.get("artifact_sha256") == {
                role: artifacts[role]["sha256"] for role in ROLES},
            "conversion evidence does not bind this camera checkpoint/context/artifact set")
    runtime = data["runtime"]
    require(isinstance(runtime, dict) and set(runtime) == {
        "executor", "libraries", "environment", "sources"}, "runtime fields")
    require(runtime["environment"] == environment(), "runtime environment drift")
    sources = {str(p.relative_to(PROJECT)): record(p)["sha256"] for p in source_paths()}
    require(runtime["sources"] == sources, "current-checkout runtime source drift")
    executor = checked_record(runtime["executor"])
    require(isinstance(runtime["libraries"], list) and len(runtime["libraries"]) >= 2,
            "actual ACL/runtime libraries must be sealed")
    libraries = [checked_record(item) for item in runtime["libraries"]]
    require(len({item["path"] for item in libraries}) == len(libraries),
            "duplicate runtime libraries")
    # Preload/library overrides must refer only to the sealed runtime files.
    dirs = {str(Path(item["path"]).parent) for item in libraries}
    ld_dirs = environment()["LD_LIBRARY_PATH"]
    require(ld_dirs is None or (all(ld_dirs.split(":"))
            and set(ld_dirs.split(":")) <= dirs), "unsealed LD_LIBRARY_PATH")
    preload = environment()["LD_PRELOAD"]
    require(preload is None or set(preload.replace(":", " ").split())
            <= {item["path"] for item in libraries}, "unsealed LD_PRELOAD")
    return {"manifest": authority, "data": data, "artifacts": artifacts,
            "executor": executor, "libraries": libraries, "sources": sources,
            "environment": environment()}


def contract():
    return load_json(HERE / "camera_contract.json")


def _typed_arguments(raw, schema):
    properties = schema["properties"]
    require(not (set(raw) - set(properties)), "unknown parameter")
    require(not (set(schema["required"]) - set(raw)), "missing required parameter")
    values = {}
    for name, text in raw.items():
        spec = properties[name]
        value = text if spec["type"] == "string" else json.loads(text)
        if spec["type"] == "integer":
            require(type(value) is int, "integer parameter type")
        elif spec["type"] == "number":
            require(type(value) in (int, float) and math.isfinite(value),
                    "finite numeric parameter required")
        else:
            require(spec["type"] == "string" and isinstance(value, str), "parameter type")
        if "enum" in spec:
            require(value in spec["enum"], "parameter outside enum")
        if "minimum" in spec:
            require(value >= spec["minimum"], "parameter below minimum")
        if "maximum" in spec:
            require(value <= spec["maximum"], "parameter above maximum")
        values[name] = value
    return values


def parse_output(raw_text, finish_reason):
    """Parse only emitted XML, never the user request or an expected answer."""
    try:
        require(isinstance(raw_text, str) and len(raw_text.encode()) <= 1 << 20,
                "raw text size/type")
        require(finish_reason == "stop", "incomplete generation: no tool plan admitted")
        # XML-bearing output is strictly a single function. Narration is kept
        # in raw_text but not silently removed to rescue a malformed tool turn.
        markers = ("<function", "</function", "<param", "</param")
        if not any(marker in raw_text for marker in markers):
            require("<" not in raw_text and ">" not in raw_text, "unsupported XML markup")
            return {"status": "NO_CALL", "calls": [], "error": None}
        require("<?" not in raw_text and "<!--" not in raw_text
                and re.search(r"<!(?!\[CDATA\[)", raw_text) is None,
                "forbidden XML declaration")
        element = ET.fromstring(raw_text.strip())
        require(element.tag == "function" and set(element.attrib) == {"name"},
                "function element shape")
        require(not (element.text or "").strip(), "unexpected function text")
        schemas = {t["function"]["name"]: t["function"]["parameters"]
                   for t in contract()["input_contract"]["tools"]}
        name = element.attrib["name"]
        require(name in schemas, "unknown function")
        params = {}
        for child in element:
            require(child.tag == "param" and set(child.attrib) == {"name"}
                    and not list(child) and not (child.tail or "").strip(),
                    "parameter element shape")
            key = child.attrib["name"]
            require(key not in params, "duplicate parameter")
            params[key] = child.text or ""
        schema = schemas[name]
        choices = schema.get("oneOf", [schema])
        matches, errors = [], []
        for choice in choices:
            try:
                matches.append(_typed_arguments(params, choice))
            except (ValueError, TypeError) as error:
                errors.append(str(error))
        require(len(matches) == 1, "schema rejected arguments: " + "; ".join(errors))
        return {"status": "VALID_SCHEMA", "calls": [
            {"name": name, "arguments": matches[0]}], "error": None}
    except (ValueError, TypeError, ET.ParseError) as error:
        return {"status": "REJECTED", "calls": [], "error": str(error)}


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "cannot load adapter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_backend(admission, max_new):
    """Only called after every explicit artifact has passed admission."""
    adapter = _module("_camera_jsonl_adapter",
                      PROJECT / "app/openclaw/src/merged_jsonl_runner.py")
    artifacts = admission["artifacts"]
    runtime = admission["data"]
    argv = ["--serve-jsonl", "--runtime-module", str(PROJECT / "app/src/merged_board_server.py"),
            "--persistent-executor", admission["executor"]["path"],
            "--decode-model", artifacts["decode"]["path"],
            "--prefill-model", artifacts["prefill"]["path"],
            "--head-model", artifacts["head"]["path"],
            "--embedding", artifacts["embedding"]["path"],
            "--context", str(runtime["context"]),
            "--prefill-context", str(runtime["prefill_context"]),
            "--transformer-output-slots", "0,1,2", "--max-new-limit", str(max_new)]
    for directory in sorted({str(Path(r["path"]).parent) for r in admission["libraries"]}):
        argv.extend(["--library-path", directory])
    return adapter.build_runner(adapter.build_parser().parse_args(argv))


def build_tokenizer(admission):
    service = _module("_camera_tokenizer_adapter",
                      PROJECT / "app/openclaw/src/openai_service.py")
    artifacts = admission["artifacts"]
    return service.MiniCPM5Tokenizer(Path(artifacts["tokenizer"]["path"]),
                                    Path(artifacts["chat_template"]["path"]))


def generate(prompt, admission, tokenizer, backend, max_new):
    require(isinstance(prompt, str) and bool(prompt.strip()), "empty user prompt")
    config = contract()["input_contract"]
    rendered, input_ids = tokenizer.encode_messages(
        [{"role": "system", "content": config["system_prompt"]},
         {"role": "user", "content": prompt}], config["tools"])
    context = admission["data"]["context"]
    require(type(max_new) is int and 1 <= max_new <= 1024, "completion budget")
    require(len(input_ids) + max_new <= context, "prompt plus completion exceeds context")
    request = {"protocol": "pico.minicpm5.runner.v1", "request_id": "camera-single-turn",
               "op": "generate", "model": "minicpm5-1b", "input_ids": input_ids,
               "max_new_tokens": max_new, "temperature": 0.0,
               "eos_token_ids": list(EOS), "reset_kv": True}
    started = time.monotonic()
    response = backend.generate(request)
    require(response.get("ok") is True and response.get("protocol") == request["protocol"]
            and response.get("request_id") == request["request_id"], "native response identity")
    ids, reason = response.get("output_ids"), response.get("finish_reason")
    require(isinstance(ids, list) and 1 <= len(ids) <= max_new
            and all(type(v) is int and 0 <= v < 130560 for v in ids), "output token IDs")
    require(not any(v in EOS for v in ids[:-1]), "generation continued after EOS")
    require((reason == "stop" and ids[-1] in EOS)
            or (reason == "length" and len(ids) == max_new and ids[-1] not in EOS),
            "native stop/EOS mismatch")
    raw_text = tokenizer.decode_structured(ids)
    parsed = parse_output(raw_text, reason)
    return {"schema": "pico.minicpm5.camera-result.v1", "model": MODEL_ID,
            "runner_model_field": "minicpm5-1b (protocol compatibility, not checkpoint identity)",
            "authority": admission, "user": prompt, "rendered_prompt": rendered,
            "prompt_sha256": sha_bytes(rendered.encode()), "input_ids": input_ids,
            "raw": {"generated_ids": ids, "generated_text": raw_text,
                    "finish_reason": reason, "generation_seconds": time.monotonic() - started},
            "parsed": parsed,
            "dry_run": {"enabled": True, "hardware_dispatches": 0,
                        "schema_plan_only": parsed["calls"],
                        "user_intent_authorization_verified": False},
            "qualification": {"profile_is_qualification": False,
                              "numeric_gate_evaluated": False,
                              "camera_business_success_evaluated": False,
                              "full_context_qualified": False}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--deployment-root", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args(argv)
    backend = None
    try:
        require(1 <= args.max_new_tokens <= 1024, "completion budget")
        before = admit_manifest(args.manifest, args.manifest_sha256,
                                args.deployment_root, args.context)
        with redirect_stdout(sys.stderr):
            tokenizer = build_tokenizer(before)
            # Budget check precedes native model admission, including huge prompts.
            _rendered, ids = tokenizer.encode_messages([
                {"role": "system", "content": contract()["input_contract"]["system_prompt"]},
                {"role": "user", "content": args.prompt}],
                contract()["input_contract"]["tools"])
            require(args.prompt.strip() and len(ids) + args.max_new_tokens <= args.context,
                    "empty or over-budget prompt")
            backend = build_backend(before, args.max_new_tokens)
            result = generate(args.prompt, before, tokenizer, backend, args.max_new_tokens)
            backend.close()
            backend = None
        after = admit_manifest(args.manifest, args.manifest_sha256,
                               args.deployment_root, args.context)
        require(before == after, "postflight authority drift")
        result["postflight"] = {"status": "PASS_IMMUTABLE_ARTIFACTS", "session_closed": True}
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"camera inference failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
