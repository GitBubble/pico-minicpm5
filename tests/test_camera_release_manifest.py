"""Lightweight portable-evidence tests; no model, board, SDK or network access."""
import copy
import hashlib
import importlib.util
import itertools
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


RULE = target.CONSENSUS_RULE
SOURCE_RECEIPTS = ["1" * 64, "2" * 64, "3" * 64]
SOURCE_PORTABLES = ["a" * 64, "b" * 64, "c" * 64]
# Three distinct board capture sessions. Only the two digests have to differ;
# one boot id and one bench lease tag across all three captures is legitimate.
CAPTURE_SESSIONS = [{"board_report_sha256": hashlib.sha256(f"board report {i}".encode()).hexdigest(),
                     "board_output_root_sha256": hashlib.sha256(f"/root/x/capture-r{i}".encode()).hexdigest(),
                     "bench_lock_tag": "camera-ctx8192-capture", "boot_id": f"boot-{i}"} for i in (1, 2, 3)]


def free_output(golden):
    return {"generated_text": golden["generated_text"], "generated_ids": list(golden["generated_ids"]),
            "finish_reason": golden["finish_reason"], "eos_token_id": golden["eos"]["token_id"]}


def case_report(index=0, disagreements=0, unstable=0):
    """Synthetic K=3 consensus case: disagree (stable, 2-of-3 wrong) on the first
    `disagreements` golden steps, then `unstable` null steps, agree elsewhere.
    Never released as inference evidence."""
    golden = GOLDEN["cases"][index]
    reference = list(golden["generated_ids"])
    top1 = [(t + 1) % 130560 if j < disagreements else None if j < disagreements + unstable else t
            for j, t in enumerate(reference)]
    return {
        "sequence": golden["sequence"],
        "input_ids_sha256": target.ids_sha(golden["input_ids"]),
        **free_output(golden),
        "forced_device_top1_token_ids": top1,
        # Synthetic scalars only, never released as inference evidence.
        "forced_cosines": [1.0] * len(reference),
        "free_aligned_cosines": [1.0] * len(reference),
        "free_outputs_per_capture": [free_output(golden) for _ in range(3)],
    }


def consensus_block(cases, per_capture_counts=None):
    """Recount the synthetic consensus arrays the way the consensus tool reports them."""
    count = sum(a == b for case, gold in zip(cases, GOLDEN["cases"])
                for a, b in zip(case["forced_device_top1_token_ids"], gold["generated_ids"]) if a is not None)
    unstable = [sum(t is None for t in case["forced_device_top1_token_ids"]) for case in cases]
    counts = [count] * 3 if per_capture_counts is None else list(per_capture_counts)
    return {"k": 3, "rule": RULE,
            "source_portable_sha256s": list(SOURCE_PORTABLES), "source_receipt_sha256s": list(SOURCE_RECEIPTS),
            "source_audit_sha256s": ["d" * 64, "e" * 64, "f" * 64],
            "per_capture_counts": counts, "min_count": min(counts), "max_count": max(counts),
            "consensus_count": count, "unstable_steps_total": sum(unstable), "per_case_unstable_steps": unstable,
            "capture_board": {"machine_id": "a3855d88c48740f78f64d2e8817c1a5c", "hostname": "orangepiaifly",
                              "device_tree_model": "Orange Pi Ai Fly eMMC"},
            "capture_boot_ids": [session["boot_id"] for session in CAPTURE_SESSIONS],
            "capture_sessions": copy.deepcopy(CAPTURE_SESSIONS)}


def comparison_report(context_tokens=8192, decode_sha="synthetic-test-only", disagreements=(), unstable=(),
                      per_capture_counts=None):
    per_case = list(disagreements) + [0] * (11 - len(disagreements))
    per_null = list(unstable) + [0] * (11 - len(unstable))
    cases = [case_report(i, per_case[i], per_null[i]) for i in range(11)]
    return {
        "schema": target.COMPARISON_SCHEMA, "completed": True,
        "context_tokens": context_tokens, "checkpoint_sha256": target.CHECKPOINT_SHA,
        "golden_sha256": target.GOLDEN_SHA, "decode_sha256": decode_sha,
        "reference_scope": target.SCOPE, "input_contract_sha256": INPUT_CONTRACT_SHA,
        "cases": cases, "consensus": consensus_block(cases, per_capture_counts),
    }


def audit_receipt(sha="synthetic-report-test-only", sessions=None):
    return {"schema": target.AUDIT_SCHEMA, "status": target.AUDIT_STATUS, "comparison_sha256": sha,
            "source_portable_sha256s": list(SOURCE_PORTABLES), "source_receipt_sha256s": list(SOURCE_RECEIPTS),
            "capture_sessions": copy.deepcopy(CAPTURE_SESSIONS if sessions is None else sessions)}


def compare(case, index=0):
    return target.compare_case(case, GOLDEN["cases"][index], sum(t is None for t in case["forced_device_top1_token_ids"]))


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
    assert result["gate"] == "forced_top1_agreement.v2.1" and result["forced_top1_threshold"] == 362
    assert result["consensus_k"] == 3
    assert [r["context_tokens"] for r in result["contexts"]] == [8192, 10240, 16384]
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [None, None, None]
    assert [r["per_capture_counts"] for r in result["contexts"]] == [None, None, None]
    assert all(r["forced_top1_threshold"] == 362 and r["consensus_k"] == 3 for r in result["contexts"])
    assert result["long_history_status"] == "NOT_TESTED"
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(draft)


def test_cli_qualification_default_fails_closed_and_check_only_accepts(draft, capsys):
    assert target.main(["--manifest", str(draft)]) == 1
    assert json.loads(capsys.readouterr().out)["qualified"] is False
    assert target.main(["--manifest", str(draft), "--check-only"]) == 0


def test_template_manifest_is_v2_1_pending_and_matches_fixture():
    template = json.loads((RELEASE / "manifest.json").read_text())
    assert template == MANIFEST
    assert template["schema"] == "camera-agent-release.v2.1" and template["gate"] == target.GATE
    assert template["gate"]["id"] == "forced_top1_agreement.v2.1"
    assert template["gate"]["operator"] == ">=" and template["gate"]["threshold"] == 362
    assert template["gate"]["of"] == 365 and "forced_cosines" in template["gate"]["report_only"]
    assert template["gate"]["consensus"] == {"k": 3, "rule": RULE} and "2-of-K majority is null" in RULE
    for row in template["contexts"]:
        assert row["camera_om_status"] == "MISSING_CAMERA_OM" and row["test_status"] == "NOT_TESTED"
        assert row["forced_top1_agreement_count"] is None and row["forced_top1_threshold"] == 362
        assert row["consensus_k"] == 3 and row["per_capture_counts"] is None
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
    lambda m: m["contexts"][0].update(consensus_k=1),
    lambda m: m["contexts"][0].update(consensus_k=2),
    lambda m: m["contexts"][0].pop("consensus_k"),
    lambda m: m["contexts"][0].update(per_capture_counts=[365, 365, 365]),
    lambda m: m["contexts"][0].pop("per_capture_counts"),
    lambda m: m["gate"].update(consensus={"k": 1, "rule": RULE}),
    lambda m: m["gate"].update(consensus={"k": 3, "rule": "single capture"}),
    lambda m: m["gate"].pop("consensus"),
    lambda m: m["gate"].update(operator=">"),
    lambda m: m["gate"].update(threshold=361),
    lambda m: m["gate"].update(of=364),
    lambda m: m["gate"]["report_only"].append("forced_top1_agreement_count"),
    lambda m: m["gate"].update(minimum_full_vocabulary_logit_cosine={"operator": ">", "threshold": 0.99}),
    lambda m: m.update(schema="camera-agent-release.v1"),
    lambda m: m.update(schema="camera-agent-release.v2"),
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


def test_v2_single_capture_release_manifest_has_no_upgrade_path(draft):
    mutate(draft, lambda m: m.update(schema="camera-agent-release.v2"))
    with pytest.raises(ValueError, match="v2 single-capture release manifest"):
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
    result = compare(case)
    steps = len(GOLDEN["cases"][0]["generated_ids"])
    assert result["forced_top1_agreement_count"] == result["forced_steps"] == steps and result["unstable_steps"] == 0
    assert result["report"]["minimum_logit_cosine"] == value
    assert "numeric_strict_gt_pass" not in result and "numeric_strict_gt_pass" not in result["report"]
    assert result["report"]["free_text_exact"] and result["report"]["free_token_ids_exact"]


def test_forced_top1_count_is_per_golden_step_and_ignores_free_arm():
    case = case_report(disagreements=3)
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    # Free-arm divergence changes report flags only, never the forced count.
    case["generated_ids"][0] += 1
    case["free_outputs_per_capture"][0]["generated_ids"][0] += 1
    case["free_aligned_cosines"] = [1.0]
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    assert not result["report"]["free_token_ids_exact"]
    assert result["report"]["free_exact_per_capture"] == [False, True, True]


def test_two_of_three_mode_is_counted_and_null_is_a_miss():
    """A 2-of-3 consensus token equal to the golden counts; a null step never does."""
    case = case_report(disagreements=1, unstable=2)
    result = compare(case)
    assert result["unstable_steps"] == 2
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    case = case_report(unstable=1)
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 1 and result["unstable_steps"] == 1
    # A golden step whose consensus is the golden token is counted even though one capture differed:
    # the consensus array carries the mode, so the case is indistinguishable from unanimous agreement.
    assert compare(case_report())["forced_top1_agreement_count"] == len(GOLDEN["cases"][0]["generated_ids"])


def test_unstable_count_mismatch_refused():
    case = case_report(unstable=2)
    for claimed in (0, 1, 3, None, "2", 2.0):
        with pytest.raises(ValueError, match="unstable-step count"):
            target.compare_case(case, GOLDEN["cases"][0], claimed)
    assert target.compare_case(case, GOLDEN["cases"][0], 2)["unstable_steps"] == 2


def test_free_text_metric_independent_from_tokens():
    case = case_report()
    case["generated_text"] += " "
    case["free_outputs_per_capture"][0]["generated_text"] += " "
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"]
    assert result["report"]["free_token_ids_exact"] and not result["report"]["free_text_exact"]


def test_capture_one_must_lead_free_outputs_and_every_capture_is_validated():
    case = case_report()
    case["generated_text"] += " "
    with pytest.raises(ValueError, match="capture 1 must lead"):
        compare(case)
    case = case_report()
    case["free_outputs_per_capture"][2]["eos_token_id"] = 1
    with pytest.raises(ValueError, match="EOS evidence mismatch \\(capture 3"):
        compare(case)
    case = case_report()
    case["free_outputs_per_capture"].pop()
    with pytest.raises(ValueError, match="free outputs per capture"):
        compare(case)


def test_no_cross_prefix_free_cosines():
    case = case_report()
    case["generated_ids"][0] += 1
    case["free_outputs_per_capture"][0]["generated_ids"][0] += 1
    with pytest.raises(ValueError, match="step count"):
        compare(case)
    case["free_aligned_cosines"] = [1.0]
    result = compare(case)
    assert not result["report"]["free_token_ids_exact"]


def test_missing_forced_device_top1_field_refused():
    case = case_report()
    del case["forced_device_top1_token_ids"]
    with pytest.raises(ValueError, match="fields drift"):
        target.compare_case(case, GOLDEN["cases"][0], 0)


@pytest.mark.parametrize("edit", [
    lambda ids: ids[:-1],
    lambda ids: ids + [ids[-1]],
    lambda ids: [],
    lambda ids: [True] + ids[1:],
    lambda ids: [-1] + ids[1:],
    lambda ids: [130560] + ids[1:],
    lambda ids: [1.0] + ids[1:],
    lambda ids: None,
    lambda ids: [None] * len(ids) + [None],
    lambda ids: ["null"] + ids[1:],
])
def test_forced_top1_count_or_type_drift_refused(edit):
    case = case_report()
    case["forced_device_top1_token_ids"] = edit(case["forced_device_top1_token_ids"])
    with pytest.raises(ValueError, match="forced device top-1"):
        target.compare_case(case, GOLDEN["cases"][0], 0)


@pytest.mark.parametrize("field,value", [
    ("eos_token_id", 1), ("finish_reason", "length"), ("input_ids_sha256", "0" * 64),
])
def test_wrong_eos_or_input_identity_refused(field, value):
    case = case_report()
    case[field] = value
    with pytest.raises(ValueError):
        compare(case)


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
    passed, count, rows, summary = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert passed is True and count == 365 and len(rows) == 11
    assert sum(row["forced_steps"] for row in rows) == 365
    assert summary == {"consensus_k": 3, "per_capture_counts": [365, 365, 365], "min_count": 365, "max_count": 365,
                       "unstable_steps_total": 0}
    report["cases"][0]["forced_cosines"][0] = 0.5  # cosine is reported, never gated
    report["cases"][1]["generated_text"] += "!"
    report["cases"][1]["free_outputs_per_capture"][0]["generated_text"] += "!"
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)
    audit["comparison_sha256"] = "wrong"
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    audit["comparison_sha256"] = "synthetic-report-test-only"
    audit["source_receipt_sha256s"] = list(reversed(SOURCE_RECEIPTS))
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def one_session_report(field=None):
    """A consensus block whose three chains all came from ONE board capture session.

    `field` limits the collision to one identifier; None collides both, which is
    what three copies of a single capture look like.
    """
    report = comparison_report()
    fields = (field,) if field else target.SESSION_BINDING_FIELDS
    for session in report["consensus"]["capture_sessions"][1:]:
        for key in fields:
            session[key] = report["consensus"]["capture_sessions"][0][key]
    return report


@pytest.mark.parametrize("field", [None, "board_report_sha256", "board_output_root_sha256"])
def test_three_chains_from_one_capture_session_refused(monkeypatch, field):
    """The K=3 independence defect: three derivations of ONE capture. Distinct derived
    file SHAs (source_audit_sha256s here) do not make them independent captures."""
    report = one_session_report(field)
    assert len(set(report["consensus"]["source_audit_sha256s"])) == 3
    context = synthetic_context(monkeypatch, report, audit_receipt(sessions=report["consensus"]["capture_sessions"]))
    with pytest.raises(ValueError, match="not three distinct board capture sessions"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_byte_repeatable_board_still_qualifies(monkeypatch):
    """Session identity never asks the device output to differ: identical per-step decisions,
    identical free text and one boot id across three genuine sessions must still qualify."""
    report = comparison_report()
    sessions = copy.deepcopy(CAPTURE_SESSIONS)
    for session in sessions:
        session["boot_id"] = "one-boot"
    report["consensus"].update(capture_boot_ids=["one-boot"] * 3, capture_sessions=sessions)
    per_capture = [case["free_outputs_per_capture"] for case in report["cases"]]
    assert all(outputs[0] == outputs[1] == outputs[2] for outputs in per_capture)
    context = synthetic_context(monkeypatch, report, audit_receipt(sessions=sessions))
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)


@pytest.mark.parametrize("edit,message", [
    (lambda s: s.pop("bench_lock_tag"), "capture session: fields drift"),
    (lambda s: s.update(extra=1), "capture session: fields drift"),
    (lambda s: s.update(board_report_sha256="deadbeef"), "capture session identity"),
    (lambda s: s.update(board_report_sha256="A" * 64), "capture session identity"),
    (lambda s: s.update(board_output_root_sha256=None), "capture session identity"),
    (lambda s: s.update(board_output_root_sha256="/root/x/capture-r2"), "capture session identity"),
    (lambda s: s.update(boot_id=""), "capture session identity"),
    (lambda s: s.update(boot_id=2), "capture session identity"),
    (lambda s: s.update(bench_lock_tag=""), "capture session identity"),
    (lambda s: s.update(boot_id="unrecorded"), "boot ids differ from the recorded capture boot ids"),
])
def test_malformed_capture_session_refused(monkeypatch, edit, message):
    report = comparison_report()
    edit(report["consensus"]["capture_sessions"][1])
    context = synthetic_context(monkeypatch, report, audit_receipt(sessions=report["consensus"]["capture_sessions"]))
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_bench_lock_tag_may_be_absent_and_may_repeat(monkeypatch):
    """The lease tag is per context, so all three captures legitimately share it; null is allowed."""
    report = comparison_report()
    report["consensus"]["capture_sessions"][2]["bench_lock_tag"] = None
    assert len({s["bench_lock_tag"] for s in report["consensus"]["capture_sessions"][:2]}) == 1
    context = synthetic_context(monkeypatch, report, audit_receipt(sessions=report["consensus"]["capture_sessions"]))
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)


@pytest.mark.parametrize("edit", [
    lambda a: a.pop("capture_sessions"),
    lambda a: a.pop("source_portable_sha256s"),
    lambda a: a.update(source_portable_sha256s=list(reversed(SOURCE_PORTABLES))[:2] + ["d" * 64]),
    lambda a: a["capture_sessions"][0].update(board_report_sha256="e" * 64),
    lambda a: a["capture_sessions"].reverse(),
])
def test_consensus_receipt_must_name_the_three_source_chains_and_sessions(monkeypatch, edit):
    """The receipt binds WHICH three captures were projected, not only which file."""
    report, audit = comparison_report(), audit_receipt()
    edit(audit)
    context = synthetic_context(monkeypatch, report, audit)
    with pytest.raises(ValueError, match="audit binding|consensus audit receipt: fields drift"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_per_capture_counts_consistency_is_reported_not_gated(monkeypatch):
    """Per-capture counts are report data bound through the consensus block; min/max must be consistent."""
    report = comparison_report(disagreements=(3,), per_capture_counts=[360, 363, 362])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, _rows, summary = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert (passed, count) == (True, 362) and summary["per_capture_counts"] == [360, 363, 362]
    assert (summary["min_count"], summary["max_count"]) == (360, 363)
    for edit in ({"min_count": 361}, {"max_count": 362}, {"per_capture_counts": [360, 363]},
                 {"per_capture_counts": [360, 363, 366]}, {"per_capture_counts": [360, 363, True]}):
        broken = comparison_report(disagreements=(3,), per_capture_counts=[360, 363, 362])
        broken["consensus"].update(edit)
        with pytest.raises(ValueError, match="per-capture counts"):
            target.completed_evidence(RELEASE, synthetic_context(monkeypatch, broken, audit_receipt()), GOLDEN, {})


def _realizable_k3(steps):
    """Every (per-capture counts, consensus count) a real K=3 run over `steps` steps can produce.

    A step is described by which of the three captures chose the golden token;
    only how many steps carry each of the eight patterns matters.
    """
    patterns = list(itertools.product((0, 1), repeat=3))

    def multiplicities(left, groups):
        if groups == 1:
            yield (left,)
            return
        for taken in range(left + 1):
            for rest in multiplicities(left - taken, groups - 1):
                yield (taken,) + rest

    realizable = set()
    for counts_per_pattern in multiplicities(steps, len(patterns)):
        rows = list(zip(patterns, counts_per_pattern))
        per_capture = tuple(sum(pattern[i] * n for pattern, n in rows) for i in range(3))
        consensus = sum(n for pattern, n in rows if sum(pattern) >= 2)
        realizable.add((per_capture, consensus))
    return realizable


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 4, 5, 6])
def test_consensus_arithmetic_bounds_are_exactly_the_realizable_set(steps):
    """Brute force: the validator's bound predicate accepts exactly the tuples a real
    2-of-3 mode can produce -- no impossible tuple accepted, no honest tuple refused."""
    accepted = {(per_capture, consensus)
                for per_capture in itertools.product(range(steps + 1), repeat=3)
                for consensus in range(steps + 1)
                if target.consensus_feasible(list(per_capture), consensus, steps)}
    assert accepted == _realizable_k3(steps)


def test_consensus_count_may_exceed_every_per_capture_count():
    """The naive guess `consensus_count <= max(per_capture_counts)` is NOT a valid bound:
    with a rotating lone dissenter each capture scores 2 of 3 while the consensus scores 3."""
    assert ((2, 2, 2), 3) in _realizable_k3(3)
    assert target.consensus_feasible([2, 2, 2], 3, 3)
    assert target.consensus_feasible([363, 363, 363], 365, 365)


@pytest.mark.parametrize("counts,bound", [
    ([365, 365, 365], "three flawless captures cannot disagree into a 362 consensus"),
    ([365, 365, 0], "two flawless captures force a 365 consensus"),
    ([365, 0, 0], "one capture alone can never form a majority"),
    ([0, 0, 0], "no capture ever hit the golden token"),
    ([200, 200, 200], "600 capture hits cannot pay for 2x362 consensus hits"),
])
def test_impossible_per_capture_counts_refused(monkeypatch, counts, bound):
    """Report-only counts are still arithmetic; a fabricated consensus block is refused."""
    assert not target.consensus_feasible(counts, 362, 365), bound
    report = comparison_report(disagreements=(3,), per_capture_counts=counts)
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="cannot produce this consensus count"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_impossible_per_capture_counts_are_rejected_json_from_the_cli(monkeypatch, tmp_path, capsys):
    """Whole-manifest control: three flawless captures cannot yield a 362 consensus."""
    honest = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: 362}, {8192: True})
    assert target.main(["--manifest", str(honest), "--check-only"]) == 0
    capsys.readouterr()
    impossible = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: 362}, {8192: True},
                                    impossible_capture_counts={8192: [365, 365, 365]})
    assert target.main(["--manifest", str(impossible), "--check-only"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REJECTED" and out["qualified"] is False
    assert "cannot produce this consensus count" in out["error"]


EULER_REFERENCE_BOARD = {"machine_id": "21509eebe15ca877921f2f26687f4529", "hostname": "localhost",
                         "device_tree_model": "Vendor SS928V100 DEMO Board"}


def test_target_board_identity_is_pinned_in_the_public_validator():
    """The pin lives in the artifact a third party runs, not only in the payload preparer."""
    assert target.TARGET_BOARD == {"machine_id": "a3855d88c48740f78f64d2e8817c1a5c",
                                   "hostname": "orangepiaifly",
                                   "device_tree_model": "Orange Pi Ai Fly eMMC"}
    assert "cross-board" in target.CROSS_BOARD_REFUSAL


@pytest.mark.parametrize("board", [
    EULER_REFERENCE_BOARD,
    dict(EULER_REFERENCE_BOARD, machine_id=target.TARGET_BOARD["machine_id"]),
    dict(target.TARGET_BOARD, machine_id=EULER_REFERENCE_BOARD["machine_id"]),
    dict(target.TARGET_BOARD, hostname="EulerPi"),
    dict(target.TARGET_BOARD, device_tree_model=EULER_REFERENCE_BOARD["device_tree_model"]),
    dict(target.TARGET_BOARD, machine_id=target.TARGET_BOARD["machine_id"].upper()),
    dict(target.TARGET_BOARD, hostname="orangepiaifly "),
])
def test_cross_board_consensus_evidence_refused(monkeypatch, board):
    """Euler evidence is cross-board reference only; it can never qualify a release."""
    report = comparison_report()
    report["consensus"]["capture_board"] = board
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="cross-board evidence"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_capture_boot_ids_are_recorded_not_pinned(monkeypatch):
    """The target board reboots on its own between captures: differing boot ids are evidence, not drift."""
    for boot_ids in (["9f0c", "2b71", "4ad3"], ["9f0c", "9f0c", "9f0c"], ["9f0c", "2b71", "9f0c"]):
        report = comparison_report()
        sessions = copy.deepcopy(CAPTURE_SESSIONS)
        for session, boot in zip(sessions, boot_ids):
            session["boot_id"] = boot
        report["consensus"].update(capture_boot_ids=boot_ids, capture_sessions=sessions)
        context = synthetic_context(monkeypatch, report, audit_receipt(sessions=sessions))
        assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)


@pytest.mark.parametrize("edit,message", [
    (lambda c: c.update(k=1), "consensus K/rule"),
    (lambda c: c.update(k=2), "consensus K/rule"),
    (lambda c: c.update(k=4), "consensus K/rule"),
    (lambda c: c.update(rule="best of three"), "consensus K/rule"),
    (lambda c: c.update(consensus_count=c["consensus_count"] + 1), "consensus count"),
    # Undercount with per-capture counts kept arithmetically possible, so the recount
    # -- not the 2-of-3 bound -- is what refuses it.
    (lambda c: c.update(consensus_count=364, per_capture_counts=[364, 364, 364],
                        min_count=364, max_count=364), "consensus count claim"),
    (lambda c: c.update(consensus_count=364), "cannot produce this consensus count"),
    (lambda c: c.update(consensus_count=True), "consensus count type"),
    (lambda c: c.update(unstable_steps_total=1), "unstable-step roster"),
    (lambda c: c["per_case_unstable_steps"].__setitem__(0, 1), "unstable-step"),
    (lambda c: c.update(source_audit_sha256s=["d" * 64] * 3), "source raw audits"),
    (lambda c: c.update(source_receipt_sha256s=["1" * 64, "2" * 64]), "source receipts"),
    (lambda c: c.update(source_portable_sha256s=["A" * 64, "b" * 64, "c" * 64]), "source portable"),
    (lambda c: c.update(capture_boot_ids=["boot-1", "boot-2"]), "capture board/boot"),
    (lambda c: c["capture_board"].update(boot_id="x"), "capture board: fields drift"),
    (lambda c: c.pop("capture_board"), "consensus: fields drift"),
])
def test_consensus_block_drift_refused(monkeypatch, edit, message):
    report = comparison_report()
    edit(report["consensus"])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_unstable_count_mismatch_between_block_and_cases_refused(monkeypatch):
    report = comparison_report(unstable=(2,))
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, rows, summary = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert (passed, count, summary["unstable_steps_total"]) == (True, 363, 2) and rows[0]["unstable_steps"] == 2
    report["consensus"]["per_case_unstable_steps"][0] = 1
    report["consensus"]["unstable_steps_total"] = 1
    with pytest.raises(ValueError, match="unstable-step count differs"):
        target.completed_evidence(RELEASE, synthetic_context(monkeypatch, report, audit_receipt()), GOLDEN, {})


@pytest.mark.parametrize("disagreements,unstable,count,expected", [
    ((3,), (), 362, True), ((4,), (), 361, False), ((2, 1), (), 362, True), ((2, 2), (), 361, False),
    ((0,), (), 365, True), ((1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), (), 354, False),
    ((), (3,), 362, True), ((), (4,), 361, False), ((2,), (1,), 362, True), ((2,), (2,), 361, False),
    ((1, 1), (0, 1), 362, True), ((1, 1), (1, 1), 361, False),
])
def test_context_qualifies_at_362_and_fails_at_361(monkeypatch, disagreements, unstable, count, expected):
    """Boundary on the consensus count: stable disagreements and unstable (null) steps both cost one."""
    report = comparison_report(disagreements=disagreements, unstable=unstable)
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, measured, rows, summary = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert (passed, measured) == (expected, count)
    assert sum(row["forced_top1_agreement_count"] for row in rows) == count
    assert summary["unstable_steps_total"] == sum(unstable) == sum(row["unstable_steps"] for row in rows)


def test_v1_comparison_evidence_refused(monkeypatch):
    report = comparison_report()
    report["schema"] = "camera-agent-context-comparison.v1"
    for case in report["cases"]:
        del case["forced_device_top1_token_ids"]
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="v1 comparison evidence is refused"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_v2_single_capture_comparison_refused_even_when_well_formed(monkeypatch):
    """A v2 portable (one capture, 365 device ids) has no upgrade path into v2.1."""
    report = comparison_report()
    report["schema"] = "camera-agent-context-comparison.v2"
    del report["consensus"]
    for case in report["cases"]:
        del case["free_outputs_per_capture"]
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="v2 single-capture comparison is refused for v2.1"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    # Relabelling the schema string is not an upgrade path either: the consensus block is required.
    report["schema"] = target.COMPARISON_SCHEMA
    with pytest.raises(ValueError, match="comparison: fields drift"):
        target.completed_evidence(RELEASE, synthetic_context(monkeypatch, report, audit_receipt()), GOLDEN, {})


@pytest.mark.parametrize("schema,message", [
    ("camera-agent-context-audit.v1", "v1 audit receipt"),
    ("camera-agent-context-audit.v2", "v2 single-capture audit receipt"),
])
def test_v1_and_v2_audit_receipts_refused_for_v2_1_comparison(monkeypatch, schema, message):
    audit = audit_receipt()
    audit["schema"] = schema
    context = synthetic_context(monkeypatch, comparison_report(), audit)
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    audit = {"schema": schema, "status": "PASS_INDEPENDENT_AUDIT", "comparison_sha256": "synthetic-report-test-only"}
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, synthetic_context(monkeypatch, comparison_report(), audit), GOLDEN, {})


def completed_manifest(monkeypatch, tmp_path, disagreements, claims, qualified, completed=(8192,), unstable=None,
                       capture_claims=None, impossible_capture_counts=None):
    """Whole-manifest validation with synthetic evidence; no dummy OM is written."""
    objects = {}
    manifest = json.loads(json.dumps(MANIFEST))
    for row in manifest["contexts"]:
        context = row["context_tokens"]
        if context not in completed:
            continue
        report = comparison_report(context, "synthetic-test-only", disagreements[context],
                                   () if unstable is None else unstable.get(context, ()),
                                   None if impossible_capture_counts is None
                                   else impossible_capture_counts.get(context))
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
            qualified=qualified[context], forced_top1_agreement_count=claims[context],
            per_capture_counts=(report["consensus"]["per_capture_counts"] if capture_claims is None
                                else capture_claims[context]))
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
    assert [r["per_capture_counts"] for r in result["contexts"]] == [[362, 362, 362], None, None]
    assert [r["qualified"] for r in result["contexts"]] == [True, False, False]
    assert result["contexts"][0]["unstable_steps_total"] == 0 and result["contexts"][0]["consensus_k"] == 3
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(path)
    for claim, qualified in ((363, True), (361, True), (362, False), (361, False)):
        path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: claim}, {8192: qualified})
        with pytest.raises(ValueError, match="agreement claim|context qualification"):
            target.validate(path, check_only=True)


def test_manifest_per_capture_counts_claim_must_equal_consensus_block(monkeypatch, tmp_path):
    for claim in ([365, 365, 365], [362, 362], None, [362, 362, 363]):
        path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: 362}, {8192: True},
                                  capture_claims={8192: claim})
        with pytest.raises(ValueError, match="per-capture count claim"):
            target.validate(path, check_only=True)


def test_unstable_steps_count_against_the_threshold_in_a_whole_manifest(monkeypatch, tmp_path):
    path = completed_manifest(monkeypatch, tmp_path, {8192: (1,)}, {8192: 362}, {8192: True}, unstable={8192: (2,)})
    result = target.validate(path, check_only=True)
    assert result["contexts"][0]["forced_top1_agreement_count"] == 362 and result["contexts"][0]["unstable_steps_total"] == 2
    path = completed_manifest(monkeypatch, tmp_path, {8192: (1,)}, {8192: 361}, {8192: False}, unstable={8192: (3,)})
    assert target.validate(path, check_only=True)["contexts"][0]["qualified"] is False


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
    assert result["status"] == "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V2_1_CONSENSUS3" and result["qualified"] is True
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
    report["consensus"] = consensus_block(report["cases"])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, rows, _ = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 365 - eos_steps == 361 and passed is False
    assert [r["forced_top1_agreement_count"] for r in rows][:4] == [len(GOLDEN["cases"][i]["generated_ids"]) - 1 for i in range(4)]
    report["cases"][3]["forced_device_top1_token_ids"][-1] = GOLDEN["cases"][3]["generated_ids"][-1]
    report["consensus"] = consensus_block(report["cases"])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, _, _ = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 362 and passed is True
    # An unstable EOS decision (no 2-of-3 majority) is also a counted miss.
    report["cases"][3]["forced_device_top1_token_ids"][-1] = None
    report["consensus"] = consensus_block(report["cases"])
    passed, count, _, summary = target.completed_evidence(Path("."), synthetic_context(monkeypatch, report, audit_receipt()), GOLDEN, {})
    assert count == 361 and passed is False and summary["unstable_steps_total"] == 1


def test_eos_step_disagreement_is_a_miss_at_case_level():
    """The last golden id of a case IS its EOS decision; a consensus flip there costs one step."""
    golden_ids = GOLDEN["cases"][0]["generated_ids"]
    case = case_report()
    assert case["forced_device_top1_token_ids"][-1] == golden_ids[-1] == 130073
    case["forced_device_top1_token_ids"][-1] = (golden_ids[-1] + 7) % 130560
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 1
    assert result["unstable_steps"] == 0
    # The free arm is untouched: only the forced EOS decision moved, and it still counts.
    assert result["report"]["free_token_ids_exact"] and result["report"]["free_eos_exact"]


def test_eos_step_null_is_a_miss_at_case_level():
    """No 2-of-3 majority on the EOS decision: the step is null and counts as a disagreement."""
    case = case_report()
    case["forced_device_top1_token_ids"][-1] = None
    result = target.compare_case(case, GOLDEN["cases"][0], 1)
    assert result["unstable_steps"] == 1
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 1
    assert result["report"]["free_eos_exact"] and result["report"]["free_token_ids_exact"]
    for claimed in (0, 2):
        with pytest.raises(ValueError, match="unstable-step count"):
            target.compare_case(case, GOLDEN["cases"][0], claimed)


@pytest.mark.parametrize("error", [
    RecursionError("maximum recursion depth exceeded while decoding a JSON object"),
    OverflowError("int too large to convert"),
    MemoryError(),
    RuntimeError("unexpected"),
])
def test_main_keeps_the_rejected_json_contract_for_any_failure(draft, capsys, monkeypatch, error):
    """Every failure -- not just the listed data errors -- prints the REJECTED line and exits 1."""
    def explode(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(target, "validate", explode)
    assert target.main(["--manifest", str(draft)]) == 1
    assert json.loads(capsys.readouterr().out) == {"status": "REJECTED", "qualified": False,
                                                   "error": str(error)}


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(2)])
def test_main_does_not_swallow_interpreter_shutdown(draft, monkeypatch, error):
    """Operator interrupt / interpreter exit is not an evidence verdict and must propagate."""
    def explode(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(target, "validate", explode)
    with pytest.raises(type(error)):
        target.main(["--manifest", str(draft)])


def test_deeply_nested_manifest_is_rejected_as_json(tmp_path, capsys):
    """A hostile manifest that blows the recursion limit still honours the REJECTED contract."""
    path = tmp_path / "manifest.json"
    path.write_text("[" * 20000 + "]" * 20000)
    assert target.main(["--manifest", str(path), "--check-only"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REJECTED" and out["qualified"] is False


def test_non_string_om_path_is_rejected_as_json(draft, capsys):
    mutate(draft, lambda m: m["contexts"][0].update(
        camera_om_status="AVAILABLE", test_status="NOT_TESTED", test_evidence=None,
        camera_om={"role": "decode", "context_tokens": 8192, "checkpoint_sha256": target.CHECKPOINT_SHA,
                   "file": {"path": 42, "bytes": 1, "sha256": "0" * 64}}))
    assert target.main(["--manifest", str(draft), "--check-only"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REJECTED" and out["qualified"] is False
