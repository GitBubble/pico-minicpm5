# SPDX-License-Identifier: Apache-2.0
"""Synthetic interface/gate tests: no board, native executor, OM or model run."""
import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "camera_agent_under_test", PROJECT / "app/camera/camera_agent.py")
camera = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(camera)


def xml(name, **params):
    return f'<function name="{name}">' + "".join(
        f'<param name="{key}">{value}</param>' for key, value in params.items()) + "</function>"


@pytest.mark.parametrize("text,arguments", [
    (xml("ptz_move", direction="left", speed="1", duration_ms="100"),
     {"direction": "left", "speed": 1, "duration_ms": 100}),
    (xml("camera_focus", mode="auto"), {"mode": "auto"}),
    (xml("camera_focus", mode="stop"), {"mode": "stop"}),
    (xml("camera_focus", mode="near", step="2"), {"mode": "near", "step": 2}),
    (xml("camera_zoom", direction="in", speed="10"), {"direction": "in", "speed": 10}),
    (xml("camera_zoom", direction="<![CDATA[in]]>", speed="1"),
     {"direction": "in", "speed": 1}),
    (xml("camera_stop_all"), {}),
])
def test_strict_schema_success_is_only_a_plan(text, arguments):
    result = camera.parse_output(text, "stop")
    assert result["status"] == "VALID_SCHEMA"
    assert result["calls"][0]["arguments"] == arguments


@pytest.mark.parametrize("text", [
    xml("ptz_move", direction="left", speed="1"),
    xml("ptz_move", action="move", direction="left", speed="1", duration_ms="100"),
    xml("ptz_move", direction="left", speed="0", duration_ms="100"),
    xml("ptz_move", direction="left", speed="11", duration_ms="100"),
    xml("ptz_move", direction="left", speed="1", duration_ms="99"),
    xml("ptz_move", direction="left", speed="1", duration_ms="5001"),
    xml("camera_zoom", direction="near", speed="1"),
    xml("camera_zoom", direction="in", speed="true"),
    xml("camera_zoom", direction="in", speed="NaN"),
    xml("camera_zoom", direction="in", speed="1.0"),
    xml("camera_zoom", direction="in", speed="large"),
    xml("camera_focus", mode="near"),
    xml("camera_focus", mode="auto", step="1"),
    xml("camera_iris", mode="auto"),
    xml("camera_stop_all") + xml("camera_stop_all"),
    '<function name="camera_stop_all"><param name="mode">auto</param></function>',
    ('<function name="camera_focus"><param name="mode">auto</param>'
     '<param name="mode">auto</param></function>'),
    '<function name="camera_focus"><param name="mode"><nested/></param></function>',
    '<function name="camera_stop_all">unexpected text</function>',
    '<?xml version="1.0"?>' + xml("camera_stop_all"),
    '<!DOCTYPE x [<!ENTITY a "test">]>' + xml("camera_stop_all"),
    '<!-- hidden -->' + xml("camera_stop_all"),
    '<function name="camera_stop_all">',
    '已停止。' + xml("camera_stop_all"),
    '<tool_call>{"name":"camera_stop_all"}</tool_call>',
])
def test_invalid_schema_never_becomes_dispatch(text):
    result = camera.parse_output(text, "stop")
    assert result["status"] == "REJECTED"
    assert result["calls"] == []
    assert result["error"]


def test_length_does_not_admit_even_complete_xml():
    assert camera.parse_output(xml("camera_stop_all"), "length")["status"] == "REJECTED"
    assert camera.parse_output("unfinished", "length")["status"] == "REJECTED"


def test_frozen_eleven_are_not_business_pass_claims():
    data = camera.contract()
    assert data["source_golden_sha256"] == (
        "8097c8f4379b3c3cc9f1f6ae621b058049044c1bb9bf05da72e4a785da1c6253")
    # The contract itself stays byte-bound by the frozen board capture scripts.
    assert data["schema"] == "pico.minicpm5.camera-contract.v1"
    assert set(data) == {"schema", "source_golden_sha256", "input_contract", "cases"}
    provenance_file = camera.HERE / "camera_contract_provenance.json"
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    assert provenance["schema"] == "pico.minicpm5.camera-contract-provenance.v1"
    contract_bytes = (camera.HERE / "camera_contract.json").read_bytes()
    assert provenance["contract_sha256"] == hashlib.sha256(contract_bytes).hexdigest()
    # The frozen board capture scripts bind these exact bytes; a rewrite must fail here first.
    assert (len(contract_bytes), hashlib.sha256(contract_bytes).hexdigest()) == (
        14408, "81fef00fef1506e989bcb51c851bb73a9ea73ba84ff54b578eccc1d14b8b6d29")
    assert provenance["source_golden_sha256"] == data["source_golden_sha256"]
    assert provenance["cases_role"] == "fidelity_references"
    origin = provenance["input_contract_provenance"]
    assert origin["customer_training_contract"] == "UNKNOWN"
    assert origin["runtime_role"] == "fail-closed dry-run filter"
    assert origin["camera_tools_sha256"].startswith("4f8958ea") and origin["authored"] == "2026-09-04"
    assert "not compliance" in provenance["fidelity_references_note"]
    assert [c["sequence"] for c in data["cases"]] == list(range(1, 12))
    assert len(data["input_contract"]["tools"]) == 5
    before = copy.deepcopy(data)
    results = [camera.parse_output(c["generated_text"], c["finish_reason"])
               for c in data["cases"]]
    assert [i + 1 for i, r in enumerate(results) if r["status"] == "NO_CALL"] == [6]
    assert sum(r["status"] == "REJECTED" for r in results) == 10
    assert data == before  # Parser must not repair or change the frozen strings.


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    for key in camera.ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "deployment"
    root.mkdir()
    paths = {}
    for role in camera.ROLES:
        path = root / (role + ".synthetic")
        path.write_bytes(f"synthetic {role} fixture, not a model".encode())
        paths[role] = path.name
    evidence = {
        "schema": "pico.minicpm5.camera-conversion-binding.v1",
        "checkpoint_sha256": camera.CHECKPOINT_SHA, "context": 8192, "prefill_context": 1024,
        "artifact_sha256": {role: camera.record(root / paths[role])["sha256"]
                            for role in camera.ROLES}}
    (root / "conversion.json").write_text(json.dumps(evidence))
    paths["conversion_evidence"] = "conversion.json"
    executor = root / "executor.synthetic"
    executor.write_bytes(b"not executable")
    libraries = [root / name for name in ("acl.synthetic", "runtime.synthetic")]
    for path in libraries:
        path.write_bytes(path.name.encode())
    manifest = camera.create_manifest(root, 8192, 1024, paths, executor, libraries)
    manifest_path = root / "camera.json"
    manifest_path.write_text(json.dumps(manifest))
    return root, manifest_path, manifest


def admit(deployment):
    root, path, _ = deployment
    return camera.admit_manifest(path, camera.record(path)["sha256"], root, 8192)


def test_manifest_hashes_every_synthetic_record(deployment):
    result = admit(deployment)
    assert len(result["artifacts"]) == 7
    assert "app/camera/camera_contract.json" in result["sources"]
    assert len(result["libraries"]) == 2


@pytest.mark.parametrize("field,value", [
    ("schema", "pico.minicpm5.runtime-profile.v2"),
    ("model_id", "minicpm5-1b"),
    ("checkpoint_sha256", "0" * 64),
    ("context", 16384),
    ("context", 8192.0),
    ("prefill_context", 16384),
])
def test_manifest_rejects_stock_identity_or_context(deployment, field, value):
    _, path, manifest = deployment
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        admit(deployment)


@pytest.mark.parametrize("role", camera.ROLES)
def test_missing_artifact_fails_before_any_runtime_import(deployment, monkeypatch, role):
    root, path, manifest = deployment
    (root / manifest["artifacts"][role]["path"]).unlink()
    monkeypatch.setattr(camera, "build_backend", lambda *a: pytest.fail("loaded native runtime"))
    monkeypatch.setattr(camera, "build_tokenizer", lambda *a: pytest.fail("loaded tokenizer"))
    assert camera.main(["--manifest", str(path), "--manifest-sha256",
                        camera.record(path)["sha256"], "--deployment-root", str(root),
                        "--context", "8192", "--prompt", "摄像头左转"]) == 2


@pytest.mark.parametrize("mutation", ["sha", "bytes", "traversal", "absolute", "source",
                                      "environment", "evidence", "library"])
def test_sealed_identity_rejects_drift(deployment, mutation):
    root, path, manifest = deployment
    if mutation == "source":
        manifest["runtime"]["sources"]["app/src/merged_board_server.py"] = "0" * 64
    elif mutation == "environment":
        manifest["runtime"]["environment"]["LD_PRELOAD"] = "unsealed.so"
    elif mutation == "evidence":
        ep = root / "conversion.json"
        ev = json.loads(ep.read_text())
        ev["artifact_sha256"]["decode"] = "0" * 64
        ep.write_text(json.dumps(ev))
        item = camera.record(ep)
        item["path"] = ep.name
        manifest["artifacts"]["conversion_evidence"] = item
    elif mutation == "library":
        manifest["runtime"]["libraries"][0]["sha256"] = "0" * 64
    else:
        item = manifest["artifacts"]["head"]
        if mutation == "sha":
            item["sha256"] = "0" * 64
        elif mutation == "bytes":
            item["bytes"] += 1
        elif mutation == "traversal":
            item["path"] = "../head.synthetic"
        else:
            item["path"] = str(root / item["path"])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        admit(deployment)


def test_bad_manifest_sha_and_duplicate_json_are_rejected(deployment):
    root, path, _ = deployment
    with pytest.raises(ValueError, match="manifest SHA drift"):
        camera.admit_manifest(path, "0" * 64, root, 8192)
    path.write_text('{"schema":1,"schema":2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        admit(deployment)


class FakeTokenizer:
    def __init__(self, text=None, prompt_length=3):
        self.text = text if text is not None else xml("camera_stop_all")
        self.prompt_length = prompt_length

    def encode_messages(self, messages, tools):
        assert messages[0]["content"] == camera.contract()["input_contract"]["system_prompt"]
        assert tools == camera.contract()["input_contract"]["tools"]
        return "synthetic prompt " + messages[1]["content"], [0] * self.prompt_length

    def decode_structured(self, ids):
        return self.text


class FakeBackend:
    def __init__(self, ids=None, reason="stop"):
        self.ids = ids if ids is not None else [18, 130073]
        self.reason, self.requests, self.closed = reason, [], False

    def generate(self, request):
        self.requests.append(copy.deepcopy(request))
        return {"protocol": request["protocol"], "request_id": request["request_id"],
                "ok": True, "output_ids": self.ids, "finish_reason": self.reason}

    def close(self):
        self.closed = True


@pytest.mark.parametrize("context", camera.CONTEXTS)
def test_context_budget_exact_fit_and_one_over(context):
    admission = {"data": {"context": context}}
    backend = FakeBackend()
    tokenizer = FakeTokenizer(prompt_length=context - 128)
    result = camera.generate("test", admission, tokenizer, backend, 128)
    assert result["raw"]["generated_ids"] == backend.ids
    tokenizer.prompt_length += 1
    with pytest.raises(ValueError, match="exceeds context"):
        camera.generate("test", admission, tokenizer, backend, 128)
    assert len(backend.requests) == 1


@pytest.mark.parametrize("ids,reason,max_new", [
    ([18], "stop", 128), ([130073, 18], "stop", 128),
    ([True, 130073], "stop", 128), ([130560, 130073], "stop", 128),
    ([], "stop", 128), ([18], "length", 128), ([130073], "length", 1),
    ([18, 130073], "context", 128),
])
def test_eos_and_raw_response_contract(ids, reason, max_new):
    with pytest.raises(ValueError):
        camera.generate("test", {"data": {"context": 8192}}, FakeTokenizer(),
                        FakeBackend(ids, reason), max_new)


def test_valid_schema_does_not_assert_user_intent_or_execute():
    backend = FakeBackend()
    result = camera.generate("不要动摄像头", {"data": {"context": 8192}},
                             FakeTokenizer(), backend, 128)
    assert result["raw"]["generated_text"] == xml("camera_stop_all")
    assert result["parsed"]["status"] == "VALID_SCHEMA"
    assert result["dry_run"]["user_intent_authorization_verified"] is False
    assert result["dry_run"]["hardware_dispatches"] == 0
    assert not any(result["qualification"].values())
    assert len(backend.requests) == 1  # No repair/second model turn.
    assert backend.requests[0]["reset_kv"] is True


def test_mock_cli_invokes_native_boundary_and_postflight(deployment, monkeypatch, capsys):
    root, path, _ = deployment
    backend = FakeBackend()
    monkeypatch.setattr(camera, "build_tokenizer", lambda *a: FakeTokenizer())
    monkeypatch.setattr(camera, "build_backend", lambda *a: backend)
    assert camera.main(["--manifest", str(path), "--manifest-sha256",
                        camera.record(path)["sha256"], "--deployment-root", str(root),
                        "--context", "8192", "--prompt", "摄像头左转"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert backend.closed and len(backend.requests) == 1
    assert result["postflight"]["status"] == "PASS_IMMUTABLE_ARTIFACTS"
    assert result["raw"]["generated_text"] == xml("camera_stop_all")


def test_mock_cli_stops_on_changed_artifact_and_closes(deployment, monkeypatch, capsys):
    root, path, manifest = deployment
    backend = FakeBackend()
    original = backend.generate

    def mutate(request):
        (root / manifest["artifacts"]["head"]["path"]).write_bytes(b"changed")
        return original(request)

    backend.generate = mutate
    monkeypatch.setattr(camera, "build_tokenizer", lambda *a: FakeTokenizer())
    monkeypatch.setattr(camera, "build_backend", lambda *a: backend)
    assert camera.main(["--manifest", str(path), "--manifest-sha256",
                        camera.record(path)["sha256"], "--deployment-root", str(root),
                        "--context", "8192", "--prompt", "test"]) == 2
    assert backend.closed and capsys.readouterr().out == ""


def test_adapter_forwards_only_new_checkout_and_explicit_models(deployment, monkeypatch):
    admission = admit(deployment)
    module = camera._module("camera_test_jsonl",
                            PROJECT / "app/openclaw/src/merged_jsonl_runner.py")
    seen = {}

    def build(args):
        seen.update(vars(args))
        return "synthetic native boundary"

    monkeypatch.setattr(module, "build_runner", build)
    monkeypatch.setattr(camera, "_module", lambda *a: module)
    assert camera.build_backend(admission, 128) == "synthetic native boundary"
    assert seen["runtime_module"] == PROJECT / "app/src/merged_board_server.py"
    assert seen["context"] == 8192 and seen["prefill_context"] == 1024
    assert seen["transformer_output_slots"] == "0,1,2"
    assert seen["decode_model"] == Path(admission["artifacts"]["decode"]["path"])
    assert not seen["reuse_session_kv"] and not seen["decode_no_cache"]


def test_real_tokenizer_all_eleven_frozen_inputs_and_xml_outputs():
    """Tokenizer-only verification, explicitly enabled with release-external assets."""
    supplied = os.environ.get("LITELM_CAMERA_TOKENIZER_ASSETS")
    if not supplied:
        pytest.skip("set LITELM_CAMERA_TOKENIZER_ASSETS to real camera tokenizer assets")
    assets = Path(supplied)
    service = camera._module("camera_real_tokenizer_test",
                             PROJECT / "app/openclaw/src/openai_service.py")
    tokenizer = service.MiniCPM5Tokenizer(assets / "tokenizer.json",
                                         assets / "chat_template.jinja")
    golden = camera.load_json(PROJECT / "release/camera_agent/cpu_short_prompt_golden.json")
    config = camera.contract()["input_contract"]
    assert golden["input_contract"]["system_prompt"] == config["system_prompt"]
    assert golden["input_contract"]["tools"] == config["tools"]
    assert len(golden["cases"]) == 11
    for case, fixture in zip(golden["cases"], camera.contract()["cases"]):
        assert case["user"] == fixture["user"]
        rendered, ids = tokenizer.encode_messages([
            {"role": "system", "content": config["system_prompt"]},
            {"role": "user", "content": case["user"]}], config["tools"])
        assert rendered.encode() == case["rendered_prompt"].encode()
        assert camera.sha_bytes(rendered.encode()) == case["prompt_sha256"]
        assert ids == case["input_ids"]
        assert fixture["generated_ids"] == case["generated_ids"]
        assert tokenizer.decode_structured(case["generated_ids"]) == case["generated_text"]


def test_sealer_synthetic_cli_and_no_overwrite(deployment, monkeypatch, capsys):
    root, _, manifest = deployment
    monkeypatch.setitem(sys.modules, "camera_agent", camera)
    sealer = camera._module("camera_sealer_test", PROJECT / "app/camera/seal_manifest.py")
    paths = root / "artifact-paths.json"
    paths.write_text(json.dumps({role: r["path"]
                                for role, r in manifest["artifacts"].items()}))
    output = root / "new-manifest.json"
    args = ["--deployment-root", str(root), "--context", "8192", "--prefill-context", "1024",
            "--artifact-paths", str(paths), "--executor", manifest["runtime"]["executor"]["path"],
            "--output", str(output)]
    for item in manifest["runtime"]["libraries"]:
        args.extend(["--library", item["path"]])
    assert sealer.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "SEALED_FILES_NOT_QUALIFICATION"
    assert result["manifest"] == camera.record(output)
    before = output.read_bytes()
    assert sealer.main(args) == 2
    assert output.read_bytes() == before


def test_current_scope_has_no_hardware_or_rule_generation_entrypoints():
    import ast

    tree = ast.parse((PROJECT / "app/camera/camera_agent.py").read_text())
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not ({"execute_tool", "dispatch", "move_camera", "rule_answer"} & names)
    assert "--execute" not in (PROJECT / "app/camera/camera_agent.py").read_text()
