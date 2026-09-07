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
FIXTURE = Path(__file__).parent / "fixtures/camera_pending_manifest.json"
MANIFEST = json.loads(FIXTURE.read_text())
INPUT_CONTRACT_SHA = target.digest(json.dumps(GOLDEN["input_contract"], sort_keys=True,
                                              separators=(",", ":"), ensure_ascii=False).encode())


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


def case_report(index=0, disagreements=0):
    golden = GOLDEN["cases"][index]
    reference = list(golden["generated_ids"])
    # Synthetic device decisions: disagree on the first `disagreements` golden
    # steps, agree elsewhere. Never released as inference evidence.
    top1 = [(t + 1) % 130560 if j < disagreements else t for j, t in enumerate(reference)]
    return {
        "sequence": golden["sequence"],
        "input_ids_sha256": target.ids_sha(golden["input_ids"]),
        "generated_text": golden["generated_text"],
        "generated_ids": reference,
        "finish_reason": golden["finish_reason"],
        "eos_token_id": golden["eos"]["token_id"],
        "forced_device_top1_token_ids": top1,
        # Synthetic scalars only, never released as inference evidence.
        "forced_cosines": [1.0] * len(reference),
        "free_aligned_cosines": [1.0] * len(reference),
    }


def comparison_report(context_tokens=8192, decode_sha="synthetic-test-only", disagreements=()):
    per_case = list(disagreements) + [0] * (11 - len(disagreements))
    return {
        "schema": target.COMPARISON_SCHEMA, "completed": True,
        "context_tokens": context_tokens, "checkpoint_sha256": target.CHECKPOINT_SHA,
        "golden_sha256": target.GOLDEN_SHA, "decode_sha256": decode_sha,
        "reference_scope": target.SCOPE, "input_contract_sha256": INPUT_CONTRACT_SHA,
        "cases": [case_report(i, per_case[i]) for i in range(11)],
    }


def audit_receipt(sha="synthetic-report-test-only"):
    return {"schema": target.AUDIT_SCHEMA, "status": "PASS_INDEPENDENT_AUDIT", "comparison_sha256": sha}


def synthetic_context(monkeypatch, report, audit, context_tokens=8192):
    context = {"context_tokens": context_tokens, "camera_om": {"file": {"sha256": "synthetic-test-only"}},
               "test_evidence": {"comparison": {"sha256": "synthetic-report-test-only"},
                                 "independent_audit": {"sha256": "synthetic-audit-test-only"}}}
    # Metadata-only synthetic test: do not create dummy OMs or infer any logits.
    monkeypatch.setattr(target, "bound", lambda root, record, ledger:
                        json.dumps(report if record is context["test_evidence"]["comparison"] else audit).encode())
    return context


def test_pending_fixture_is_honest_but_not_qualified(draft):
    result = target.validate(draft, check_only=True)
    assert result["qualified"] is False
    assert result["status"] == "VALID_UNQUALIFIED_MANIFEST"
    assert result["gate"] == "forced_top1_agreement.v2" and result["forced_top1_threshold"] == 362
    assert [r["context_tokens"] for r in result["contexts"]] == [8192, 10240, 16384]
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [None, None, None]
    assert all(r["forced_top1_threshold"] == 362 for r in result["contexts"])
    assert result["long_history_status"] == "NOT_TESTED"
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(draft)


def test_cli_qualification_default_fails_closed_and_check_only_accepts(draft, capsys):
    assert target.main(["--manifest", str(draft)]) == 1
    assert json.loads(capsys.readouterr().out)["qualified"] is False
    assert target.main(["--manifest", str(draft), "--check-only"]) == 0


def test_template_manifest_is_v2_pending_and_matches_fixture():
    template = json.loads((RELEASE / "manifest.json").read_text())
    assert template == MANIFEST
    assert template["schema"] == "camera-agent-release.v2" and template["gate"] == target.GATE
    assert template["gate"]["operator"] == ">=" and template["gate"]["threshold"] == 362
    assert template["gate"]["of"] == 365 and "forced_cosines" in template["gate"]["report_only"]
    for row in template["contexts"]:
        assert row["camera_om_status"] == "MISSING_CAMERA_OM" and row["test_status"] == "NOT_TESTED"
        assert row["forced_top1_agreement_count"] is None and row["forced_top1_threshold"] == 362
        assert row["qualified"] is False


def test_all_11_prompts_original_numbering_and_eos():
    assert [c["user"] for c in GOLDEN["cases"]] == [
        "摄像头左转", "云台抬头", "焦距拉近一点", "光圈开大一点", "设置自动光圈",
        "摄像头有哪些控制方式", "变焦拉近", "光圈开大一点", "切到自动光圈",
        "对焦到近处", "画面过曝，把光圈缩小",
    ]
    assert [c["source_label"] for c in GOLDEN["cases"]][2:4] == ["3（第一条）", "3（第二条）"]
    assert sum(len(c["generated_ids"]) for c in GOLDEN["cases"]) == 365 == target.FORCED_STEPS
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
    lambda m: m["contexts"][0].update(forced_top1_agreement_count=362),
    lambda m: m["contexts"][0].update(forced_top1_agreement_count=0),
    lambda m: m["contexts"][0].update(forced_top1_threshold=361),
    lambda m: m["contexts"][0].pop("forced_top1_agreement_count"),
    lambda m: m["gate"].update(operator=">"),
    lambda m: m["gate"].update(threshold=361),
    lambda m: m["gate"].update(of=364),
    lambda m: m["gate"]["report_only"].append("forced_top1_agreement_count"),
    lambda m: m["gate"].update(minimum_full_vocabulary_logit_cosine={"operator": ">", "threshold": 0.99}),
    lambda m: m.update(schema="camera-agent-release.v1"),
    lambda m: m.update(long_history_status="PASS"),
    lambda m: m.update(checkpoint_sha256="0" * 64),
    lambda m: m.update(stock_release="v0.2.0"),
    lambda m: m["golden"].update(path="../cpu_short_prompt_golden.json"),
])
def test_false_claims_and_contract_mutations_refused(draft, mutation):
    mutate(draft, mutation)
    with pytest.raises((ValueError, KeyError)):
        target.validate(draft, check_only=True)


def test_v1_release_manifest_has_no_upgrade_path(draft):
    mutate(draft, lambda m: m.update(schema="camera-agent-release.v1"))
    with pytest.raises(ValueError, match="v1 release manifest"):
        target.validate(draft, check_only=True)


def test_golden_tamper_and_missing_refused(draft):
    path = draft.parent / "cpu_short_prompt_golden.json"
    path.write_bytes(path.read_bytes().replace("摄像头左转".encode(), "摄像头右转".encode()))
    with pytest.raises(ValueError, match="SHA/size"):
        target.validate(draft, check_only=True)
    path.unlink()
    with pytest.raises(ValueError, match="artifact"):
        target.validate(draft, check_only=True)


@pytest.mark.parametrize("value", [0.5, 0.989, 0.99, 0.990000001])
def test_cosine_is_report_only_and_never_decides(value):
    case = case_report()
    case["forced_cosines"][12] = value
    result = target.compare_case(case, GOLDEN["cases"][0])
    steps = len(GOLDEN["cases"][0]["generated_ids"])
    assert result["forced_top1_agreement_count"] == result["forced_steps"] == steps
    assert result["report"]["minimum_logit_cosine"] == value
    assert "numeric_strict_gt_pass" not in result and "numeric_strict_gt_pass" not in result["report"]
    assert result["report"]["free_text_exact"] and result["report"]["free_token_ids_exact"]


def test_forced_top1_count_is_per_golden_step_and_ignores_free_arm():
    case = case_report(disagreements=3)
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    # Free-arm divergence changes report flags only, never the forced count.
    case["generated_ids"][0] += 1
    case["free_aligned_cosines"] = [1.0]
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    assert not result["report"]["free_token_ids_exact"]


def test_free_text_metric_independent_from_tokens():
    case = case_report()
    case["generated_text"] += " "
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert result["forced_top1_agreement_count"] == result["forced_steps"]
    assert result["report"]["free_token_ids_exact"] and not result["report"]["free_text_exact"]


def test_no_cross_prefix_free_cosines():
    case = case_report()
    case["generated_ids"][0] += 1
    with pytest.raises(ValueError, match="step count"):
        target.compare_case(case, GOLDEN["cases"][0])
    case["free_aligned_cosines"] = [1.0]
    result = target.compare_case(case, GOLDEN["cases"][0])
    assert not result["report"]["free_token_ids_exact"]


def test_missing_forced_device_top1_field_refused():
    case = case_report()
    del case["forced_device_top1_token_ids"]
    with pytest.raises(ValueError, match="fields drift"):
        target.compare_case(case, GOLDEN["cases"][0])


@pytest.mark.parametrize("edit", [
    lambda ids: ids[:-1],
    lambda ids: ids + [ids[-1]],
    lambda ids: [],
    lambda ids: [True] + ids[1:],
    lambda ids: [-1] + ids[1:],
    lambda ids: [130560] + ids[1:],
    lambda ids: [1.0] + ids[1:],
    lambda ids: None,
])
def test_forced_top1_count_or_type_drift_refused(edit):
    case = case_report()
    case["forced_device_top1_token_ids"] = edit(case["forced_device_top1_token_ids"])
    with pytest.raises(ValueError, match="forced device top-1"):
        target.compare_case(case, GOLDEN["cases"][0])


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


def test_completed_evidence_counts_forced_top1_and_binds_audit(monkeypatch):
    report, audit = comparison_report(), audit_receipt()
    context = synthetic_context(monkeypatch, report, audit)
    passed, count, rows = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert passed is True and count == 365 and len(rows) == 11
    assert sum(row["forced_steps"] for row in rows) == 365
    report["cases"][0]["forced_cosines"][0] = 0.5  # cosine is reported, never gated
    report["cases"][1]["generated_text"] += "!"
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)
    audit["comparison_sha256"] = "wrong"
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


@pytest.mark.parametrize("disagreements,count,expected", [
    ((3,), 362, True), ((4,), 361, False), ((2, 1), 362, True), ((2, 2), 361, False),
    ((0,), 365, True), ((1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), 354, False),
])
def test_context_qualifies_at_362_and_fails_at_361(monkeypatch, disagreements, count, expected):
    context = synthetic_context(monkeypatch, comparison_report(disagreements=disagreements), audit_receipt())
    passed, measured, rows = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert (passed, measured) == (expected, count)
    assert sum(row["forced_top1_agreement_count"] for row in rows) == count


def test_v1_comparison_evidence_refused(monkeypatch):
    report = comparison_report()
    report["schema"] = "camera-agent-context-comparison.v1"
    for case in report["cases"]:
        del case["forced_device_top1_token_ids"]
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="v1 comparison evidence is refused"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_v1_audit_receipt_refused_for_v2_comparison(monkeypatch):
    audit = audit_receipt()
    audit["schema"] = "camera-agent-context-audit.v1"
    context = synthetic_context(monkeypatch, comparison_report(), audit)
    with pytest.raises(ValueError, match="v1 audit receipt"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def completed_manifest(monkeypatch, tmp_path, disagreements, claims, qualified, completed=(8192,)):
    """Whole-manifest validation with synthetic evidence; no dummy OM is written."""
    objects = {}
    manifest = json.loads(json.dumps(MANIFEST))
    for row in manifest["contexts"]:
        context = row["context_tokens"]
        if context not in completed:
            continue
        report = comparison_report(context, "synthetic-test-only", disagreements[context])
        objects[f"evidence/ctx{context}/comparison.json"] = report
        objects[f"evidence/ctx{context}/independent-audit.json"] = audit_receipt(f"synthetic-report-{context}")
        row.update(camera_om_status="AVAILABLE", camera_om={
            "role": "decode", "context_tokens": context, "checkpoint_sha256": target.CHECKPOINT_SHA,
            "file": {"path": f"models/ctx{context}/decode.om", "bytes": 1, "sha256": "synthetic-test-only"}},
            test_status="COMPLETED", test_evidence={
                "comparison": {"path": f"evidence/ctx{context}/comparison.json", "bytes": 1,
                               "sha256": f"synthetic-report-{context}"},
                "independent_audit": {"path": f"evidence/ctx{context}/independent-audit.json", "bytes": 1,
                                      "sha256": f"synthetic-audit-{context}"}},
            qualified=qualified[context], forced_top1_agreement_count=claims[context])
    manifest["qualified"] = all(row["qualified"] for row in manifest["contexts"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    def synthetic_bound(root, record, ledger, load=True):
        if record["path"] == "cpu_short_prompt_golden.json":
            assert record["sha256"] == target.GOLDEN_SHA
            return (RELEASE / record["path"]).read_bytes()
        if record["path"].endswith(".om"):
            return None
        return json.dumps(objects[record["path"]]).encode()

    monkeypatch.setattr(target, "bound", synthetic_bound)
    return path


def test_manifest_count_claim_must_equal_recount(monkeypatch, tmp_path):
    path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: 362}, {8192: True})
    result = target.validate(path, check_only=True)
    assert result["status"] == "VALID_UNQUALIFIED_MANIFEST" and result["qualified"] is False
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [362, None, None]
    assert [r["qualified"] for r in result["contexts"]] == [True, False, False]
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(path)
    for claim, qualified in ((363, True), (361, True), (362, False), (361, False)):
        path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: claim}, {8192: qualified})
        with pytest.raises(ValueError, match="agreement claim|context qualification"):
            target.validate(path, check_only=True)


def test_one_flip_below_threshold_is_valid_but_unqualified(monkeypatch, tmp_path):
    path = completed_manifest(monkeypatch, tmp_path, {8192: (4,)}, {8192: 361}, {8192: False})
    result = target.validate(path, check_only=True)
    assert result["contexts"][0]["qualified"] is False
    assert result["contexts"][0]["forced_top1_agreement_count"] == 361
    with pytest.raises(ValueError, match="context qualification"):
        target.validate(completed_manifest(monkeypatch, tmp_path, {8192: (4,)}, {8192: 361}, {8192: True}),
                        check_only=True)


def test_all_three_contexts_at_threshold_qualify_release(monkeypatch, tmp_path):
    flips = {8192: (3,), 10240: (1, 2), 16384: ()}
    claims, qualified = {8192: 362, 10240: 362, 16384: 365}, {c: True for c in flips}
    path = completed_manifest(monkeypatch, tmp_path, flips, claims, qualified, completed=tuple(flips))
    result = target.validate(path)
    assert result["status"] == "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V2" and result["qualified"] is True
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [362, 362, 365]
    assert result["raw_logits_recomputed"] is False and result["camera_dispatch_allowed"] is False
    flips[16384] = (2, 2)
    with pytest.raises(ValueError, match="context qualification"):
        target.validate(completed_manifest(monkeypatch, tmp_path, flips, {**claims, 16384: 361}, qualified,
                                           completed=tuple(flips)))


def test_eos_decision_is_a_counted_forced_step(monkeypatch, draft):
    """The last golden step is the EOS decision; a device disagreement there must count."""
    report = comparison_report()
    eos_steps = 0
    for case in report["cases"][:4]:
        ids = case["forced_device_top1_token_ids"]
        assert ids[-1] in (1, 130073)  # golden ends with EOS
        ids[-1] = (ids[-1] + 7) % 130560
        eos_steps += 1
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, rows = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 365 - eos_steps == 361 and passed is False
    assert [r["forced_top1_agreement_count"] for r in rows][:4] == [len(GOLDEN["cases"][i]["generated_ids"]) - 1 for i in range(4)]
    report["cases"][3]["forced_device_top1_token_ids"][-1] = GOLDEN["cases"][3]["generated_ids"][-1]
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, _ = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 362 and passed is True


def test_non_string_om_path_is_rejected_as_json(draft, capsys):
    mutate(draft, lambda m: m["contexts"][0].update(
        camera_om_status="AVAILABLE", test_status="NOT_TESTED", test_evidence=None,
        camera_om={"role": "decode", "context_tokens": 8192, "checkpoint_sha256": target.CHECKPOINT_SHA,
                   "file": {"path": 42, "bytes": 1, "sha256": "0" * 64}}))
    assert target.main(["--manifest", str(draft), "--check-only"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REJECTED" and out["qualified"] is False
