"""Lightweight portable-evidence tests; no model, board, SDK or network access."""
import importlib.util
import json
from pathlib import Path

import pytest

RELEASE = Path(__file__).resolve().parents[1] / "release" / "camera_agent"
SPEC = importlib.util.spec_from_file_location("camera_manifest_validator", RELEASE / "validate_manifest.py")
target = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(target)
GOLDEN = json.loads((RELEASE / "cpu_short_prompt_golden.json").read_text())
# A fixed pending fixture keeps unit tests independent of multi-GB release
# assets. The real public manifest is replaced by actual audited evidence at
# publication; missing model files must still fail closed in the real validator.
MANIFEST = json.loads((Path(__file__).parent / "fixtures/camera_pending_manifest.json").read_text())


@pytest.fixture
def draft(tmp_path):
    golden = RELEASE / "cpu_short_prompt_golden.json"
    (tmp_path / golden.name).write_bytes(golden.read_bytes())
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(MANIFEST))
    return path


def mutate(path, callback):
    value = json.loads(path.read_text())
    callback(value)
    path.write_text(json.dumps(value))


def case_report(index=0):
    golden = GOLDEN["cases"][index]
    return {
        "sequence": golden["sequence"],
        "input_ids_sha256": target.ids_sha(golden["input_ids"]),
        "generated_text": golden["generated_text"],
        "generated_ids": list(golden["generated_ids"]),
        "finish_reason": golden["finish_reason"],
        "eos_token_id": golden["eos"]["token_id"],
        # Synthetic scalars only, never released as inference evidence.
        "forced_cosines": [1.0] * len(golden["generated_ids"]),
        "free_aligned_cosines": [1.0] * len(golden["generated_ids"]),
    }


def test_pending_fixture_is_honest_but_not_qualified(draft):
    result = target.validate(draft, check_only=True)
    assert result["qualified"] is False
    assert [r["context_tokens"] for r in result["contexts"]] == [8192, 10240, 16384]
    assert result["long_history_status"] == "NOT_TESTED"
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(draft)


def test_cli_qualification_default_fails_closed_and_check_only_accepts(draft, capsys):
    assert target.main(["--manifest", str(draft)]) == 1
    assert json.loads(capsys.readouterr().out)["qualified"] is False
    assert target.main(["--manifest", str(draft), "--check-only"]) == 0


def test_all_11_prompts_original_numbering_and_eos():
    assert [c["user"] for c in GOLDEN["cases"]] == [
        "摄像头左转", "云台抬头", "焦距拉近一点", "光圈开大一点", "设置自动光圈",
        "摄像头有哪些控制方式", "变焦拉近", "光圈开大一点", "切到自动光圈",
        "对焦到近处", "画面过曝，把光圈缩小",
    ]
    assert [c["source_label"] for c in GOLDEN["cases"]][2:4] == ["3（第一条）", "3（第二条）"]
    assert sum(len(c["generated_ids"]) for c in GOLDEN["cases"]) == 365
    for number, case in enumerate(GOLDEN["cases"], 1):
        assert case["sequence"] == number
        assert len(case["input_ids"]) == case["prompt_token_count"]
        assert 822 <= case["prompt_token_count"] <= 826
        assert target.digest(case["rendered_prompt"].encode()) == case["prompt_sha256"]
        assert case["generated_ids"][-1] == case["eos"]["token_id"] == 130073
        assert case["eos"]["generation_index"] == len(case["generated_ids"]) - 1
        assert case["eos"]["absolute_input_position"] == len(case["input_ids"]) + len(case["generated_ids"]) - 2
        assert case["finish_reason"] == "stop" and case["eos"]["terminated_by_eos"]
    assert GOLDEN["not_long_history_golden"] is True
    assert GOLDEN["input_contract"]["conversation_history"] is None


def test_delivery_has_no_local_paths_or_credentials():
    for name in ("manifest.json", "cpu_short_prompt_golden.json"):
        content = (RELEASE / name).read_text()
        # Assemble private-path test markers so the source-release scanner
        # does not mistake the test's own literals for leaked host paths.
        assert ("/" + "Users/") not in content and ("/" + "home/") not in content
        assert "password" not in content.lower()


@pytest.mark.parametrize("mutation", [
    lambda m: m.update(qualified=True),
    lambda m: m["contexts"][0].update(qualified=True),
    lambda m: m["contexts"][0].update(test_status="COMPLETED"),
    lambda m: m["contexts"][0].update(camera_om={"sha256": "0" * 64}),
    lambda m: m["contexts"][0].update(context_tokens=1024),
    lambda m: m["gate"]["minimum_full_vocabulary_logit_cosine"].update(operator=">="),
    lambda m: m["gate"]["minimum_full_vocabulary_logit_cosine"].update(threshold=0.98),
    lambda m: m.update(long_history_status="PASS"),
    lambda m: m.update(checkpoint_sha256="0" * 64),
    lambda m: m.update(stock_release="v0.2.0"),
    lambda m: m["golden"].update(path="../cpu_short_prompt_golden.json"),
])
def test_false_claims_and_contract_mutations_refused(draft, mutation):
    mutate(draft, mutation)
    with pytest.raises((ValueError, KeyError)):
        target.validate(draft, check_only=True)


def test_golden_tamper_and_missing_refused(draft):
    path = draft.parent / "cpu_short_prompt_golden.json"
    path.write_bytes(path.read_bytes().replace("摄像头左转".encode(), "摄像头右转".encode()))
    with pytest.raises(ValueError, match="SHA/size"):
        target.validate(draft, check_only=True)
    path.unlink()
    with pytest.raises(ValueError, match="artifact"):
        target.validate(draft, check_only=True)


@pytest.mark.parametrize("value,expected", [(0.989, False), (0.99, False), (0.990000001, True)])
def test_strict_minimum_is_not_mean_or_ge(value, expected):
    case = case_report()
    case["forced_cosines"][12] = value
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert result["minimum_logit_cosine"] == value
    assert result["numeric_strict_gt_pass"] is expected
    assert result["free_text_exact"] and result["free_token_ids_exact"]


def test_free_text_metric_independent_from_tokens():
    case = case_report()
    case["generated_text"] += " "
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert result["numeric_strict_gt_pass"] and result["free_token_ids_exact"]
    assert not result["free_text_exact"]


def test_no_cross_prefix_free_cosines():
    case = case_report()
    case["generated_ids"][0] += 1
    with pytest.raises(ValueError, match="step count"):
        target.compare_case(case, GOLDEN["cases"][0])
    case["free_aligned_cosines"] = [1.0]
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert not result["free_token_ids_exact"]


@pytest.mark.parametrize("field,value", [
    ("eos_token_id", 1), ("finish_reason", "length"), ("input_ids_sha256", "0" * 64),
])
def test_wrong_eos_or_input_identity_refused(field, value):
    case = case_report()
    case[field] = value
    with pytest.raises(ValueError):
        target.compare_case(case, GOLDEN["cases"][0])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, None])
def test_nonfinite_or_nonnumeric_cosine_refused(value):
    with pytest.raises(ValueError):
        target.cosine_values([value], 1)


def test_duplicate_json_keys_refused():
    with pytest.raises(ValueError, match="duplicate"):
        target.read_json('{"qualified": false, "qualified": true}')


def test_available_record_cannot_hide_missing_om(draft):
    def change(manifest):
        context = manifest["contexts"][0]
        context.update(camera_om_status="AVAILABLE", camera_om={
            "role": "decode", "context_tokens": 8192, "checkpoint_sha256": target.CHECKPOINT_SHA,
            "file": {"path": "missing.om", "bytes": 1, "sha256": "0" * 64},
        })
    mutate(draft, change)
    with pytest.raises(ValueError, match="artifact"):
        target.validate(draft, check_only=True)


def test_completed_comparison_requires_exact_audit_binding(monkeypatch):
    report = {
        "schema": "camera-agent-context-comparison.v1", "completed": True,
        "context_tokens": 8192, "checkpoint_sha256": target.CHECKPOINT_SHA,
        "golden_sha256": target.GOLDEN_SHA, "decode_sha256": "synthetic-test-only",
        "reference_scope": target.SCOPE,
        "input_contract_sha256": target.digest(json.dumps(GOLDEN["input_contract"], sort_keys=True,
                                                          separators=(",", ":"), ensure_ascii=False).encode()),
        "cases": [case_report(i) for i in range(11)],
    }
    audit = {"schema": "camera-agent-context-audit.v1", "status": "PASS_INDEPENDENT_AUDIT",
             "comparison_sha256": "synthetic-report-test-only"}
    context = {"context_tokens": 8192, "camera_om": {"file": {"sha256": "synthetic-test-only"}},
               "test_evidence": {"comparison": {"sha256": "synthetic-report-test-only"},
                                 "independent_audit": {"sha256": "synthetic-audit-test-only"}}}
    # Metadata-only synthetic test: do not create dummy OMs or infer any logits.
    monkeypatch.setattr(target, "bound", lambda root, record, ledger:
                        json.dumps(report if record is context["test_evidence"]["comparison"] else audit).encode())
    passed, rows = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert passed and len(rows) == 11
    report["cases"][0]["forced_cosines"][0] = 0.99
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[0] is False
    audit["comparison_sha256"] = "wrong"
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
