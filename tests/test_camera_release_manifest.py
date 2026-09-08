"""Lightweight portable-evidence tests; no model, board, SDK or network access."""
import copy
import hashlib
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


CAVEAT = target.SINGLE_CAPTURE_SAMPLING_CAVEAT
# The ONE board capture session a v3 context ships. Everything but `board` is
# recorded rather than pinned; `board` must be the target board.
CAPTURE = {
    "board": {"machine_id": "a3855d88c48740f78f64d2e8817c1a5c", "hostname": "orangepiaifly",
              "device_tree_model": "Orange Pi Ai Fly eMMC"},
    "boot_id": "cfedbfc6-ba03-47e1-98d1-75fb8d56a37e",
    "board_report_sha256": hashlib.sha256(b"board report").hexdigest(),
    "board_output_root_sha256": hashlib.sha256(b"/root/x/strict11-ctx8192").hexdigest(),
    "bench_lock_tag": "camera-ctx8192-capture",
    "raw_audit_sha256": hashlib.sha256(b"orange raw audit").hexdigest(),
}


def case_report(index=0, disagreements=0):
    """Synthetic single-capture case: the device disagrees on the first
    `disagreements` golden steps and agrees elsewhere. Never released as
    inference evidence."""
    golden = GOLDEN["cases"][index]
    reference = list(golden["generated_ids"])
    top1 = [(t + 1) % 130560 if j < disagreements else t for j, t in enumerate(reference)]
    return {
        "sequence": golden["sequence"],
        "input_ids_sha256": target.ids_sha(golden["input_ids"]),
        "generated_text": golden["generated_text"],
        "generated_ids": list(golden["generated_ids"]),
        "finish_reason": golden["finish_reason"],
        "eos_token_id": golden["eos"]["token_id"],
        "forced_device_top1_token_ids": top1,
        # Synthetic scalars only, never released as inference evidence.
        "forced_cosines": [1.0] * len(reference),
        "free_aligned_cosines": [1.0] * len(reference),
    }


def recount(cases):
    """The agreement count the projector reports, recomputed from the synthetic cases."""
    return sum(a == b for case, gold in zip(cases, GOLDEN["cases"])
               for a, b in zip(case["forced_device_top1_token_ids"], gold["generated_ids"]))


def comparison_report(context_tokens=8192, decode_sha="synthetic-test-only", disagreements=(), capture=None,
                      count=None):
    per_case = list(disagreements) + [0] * (11 - len(disagreements))
    cases = [case_report(i, per_case[i]) for i in range(11)]
    return {
        "schema": target.COMPARISON_SCHEMA, "completed": True,
        "context_tokens": context_tokens, "checkpoint_sha256": target.CHECKPOINT_SHA,
        "golden_sha256": target.GOLDEN_SHA, "decode_sha256": decode_sha,
        "reference_scope": target.SCOPE, "input_contract_sha256": INPUT_CONTRACT_SHA,
        "cases": cases, "capture": copy.deepcopy(CAPTURE if capture is None else capture),
        "forced_top1_agreement_count": recount(cases) if count is None else count,
    }


def audit_receipt(sha="synthetic-report-test-only", capture=None):
    return {"schema": target.AUDIT_SCHEMA, "status": target.AUDIT_STATUS, "comparison_sha256": sha,
            "capture": copy.deepcopy(CAPTURE if capture is None else capture)}


def compare(case, index=0):
    return target.compare_case(case, GOLDEN["cases"][index])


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
    assert result["gate"] == "forced_top1_agreement.v3" and result["forced_top1_threshold"] == 362
    assert result["evidence_captures_per_context"] == 1
    assert result["single_capture_sampling_caveat"] == CAVEAT
    assert [r["context_tokens"] for r in result["contexts"]] == [8192, 10240, 16384]
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [None, None, None]
    assert [r["capture_board"] for r in result["contexts"]] == [None, None, None]
    assert [r["capture_boot_id"] for r in result["contexts"]] == [None, None, None]
    assert all(r["forced_top1_threshold"] == 362 and r["evidence_captures_per_context"] == 1
               for r in result["contexts"])
    assert result["long_history_status"] == "NOT_TESTED"
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(draft)


def test_cli_qualification_default_fails_closed_and_check_only_accepts(draft, capsys):
    assert target.main(["--manifest", str(draft)]) == 1
    assert json.loads(capsys.readouterr().out)["qualified"] is False
    assert target.main(["--manifest", str(draft), "--check-only"]) == 0


def test_template_manifest_is_v3_pending_and_matches_fixture():
    template = json.loads((RELEASE / "manifest.json").read_text())
    assert template == MANIFEST
    assert template["schema"] == "camera-agent-release.v3" and template["gate"] == target.GATE
    assert template["gate"]["id"] == "forced_top1_agreement.v3"
    assert template["gate"]["operator"] == ">=" and template["gate"]["threshold"] == 362
    assert template["gate"]["of"] == 365 and "forced_cosines" in template["gate"]["report_only"]
    assert template["gate"]["evidence_captures_per_context"] == 1
    assert template["gate"]["single_capture_sampling_caveat"] == CAVEAT
    # v2.1's consensus vocabulary is gone from the shipped record, not merely bypassed.
    assert "consensus" not in template["gate"] and "per_capture_counts" not in json.dumps(template)
    for row in template["contexts"]:
        assert row["camera_om_status"] == "MISSING_CAMERA_OM" and row["test_status"] == "NOT_TESTED"
        assert row["forced_top1_agreement_count"] is None and row["forced_top1_threshold"] == 362
        assert row["capture_board"] is None and row["capture_boot_id"] is None
        assert "consensus_k" not in row and "per_capture_counts" not in row
        assert row["qualified"] is False


def test_single_capture_sampling_caveat_is_pinned_and_names_the_characterization():
    """The count is one sample of a non-deterministic device; the block says so, exactly."""
    assert CAVEAT["evidence_captures_per_context"] == 1 == target.CAPTURES_PER_CONTEXT
    assert CAVEAT["device_repeatability"] == "characterized non-deterministic"
    assert CAVEAT["count_is_one_sample"] is True
    assert "ONE SAMPLE" in CAVEAT["reproducibility"] and "not a reproducible number" in CAVEAT["reproducibility"]
    # What varies: lane 15 (index = 15 mod 16), +-1 code, layer-6 attention Vector stage.
    assert "15 mod 16" in CAVEAT["what_varies"] and "+-1 code" in CAVEAT["what_varies"]
    assert "Vector stage" in CAVEAT["what_varies"]
    assert CAVEAT["characterization_artifacts"] == [
        {"path": "reports/orangepi-l6-repeatability-phase1-verdict-r1-20260908.json", "bytes": 11185,
         "sha256": "23f172f921f00cdc4912fa1baa10ae1e28f1e6e577a18370427d09def7c40c51"},
        {"path": "reports/orangepi-l6-phase1b-d1-r1-20260908.json", "bytes": 28759,
         "sha256": "44b68bb24620e6a65e11a713f0ce56a2e7da740bda9a7e16eed27ba756d51035"},
        {"path": "ORANGEPI_LANE15_VECTOR_NONDETERMINISM_REPORT_20260908.md", "bytes": 67309,
         "sha256": "d55dcbe7fa6e7afe98078cf995cf82b80c3468cd0e7d32b241678336d1ea70a8"},
    ]


def test_caveat_block_missing_is_rejected(draft, capsys):
    """A gate record without the caveat mislabels its own evidence and never validates."""
    mutate(draft, lambda m: m["gate"].pop("single_capture_sampling_caveat"))
    with pytest.raises(ValueError, match="must carry the single_capture_sampling_caveat block"):
        target.validate(draft, check_only=True)
    assert target.main(["--manifest", str(draft), "--check-only"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REJECTED" and out["qualified"] is False
    assert "single_capture_sampling_caveat" in out["error"] and "ONE SAMPLE" in out["error"]


@pytest.mark.parametrize("edit", [
    lambda c: c.update(evidence_captures_per_context=3),
    lambda c: c.update(device_repeatability="byte-repeatable"),
    lambda c: c.update(device_repeatability="characterized non-deterministic (minor)"),
    lambda c: c.update(count_is_one_sample=False),
    lambda c: c.update(reproducibility="the count is reproducible"),
    lambda c: c.update(what_varies="nothing measurable"),
    lambda c: c.pop("what_varies"),
    lambda c: c.pop("characterization_artifacts"),
    lambda c: c.update(characterization_artifacts=[]),
    lambda c: c["characterization_artifacts"].pop(),
    lambda c: c["characterization_artifacts"][0].update(sha256="0" * 64),
    lambda c: c["characterization_artifacts"][1].update(bytes=1),
    lambda c: c.update(extra="softening note"),
])
def test_caveat_block_altered_is_rejected(draft, capsys, edit):
    """The honesty block is pinned verbatim: it may not be softened, trimmed or re-worded."""
    mutate(draft, lambda m: edit(m["gate"]["single_capture_sampling_caveat"]))
    with pytest.raises(ValueError, match="single_capture_sampling_caveat drift"):
        target.validate(draft, check_only=True)
    assert target.main(["--manifest", str(draft), "--check-only"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "REJECTED"


def test_caveat_travels_with_the_verdict(monkeypatch, tmp_path):
    """A consumer cannot read the qualified count without the caveat attached to it."""
    flips = {8192: (3,), 10240: (1, 2), 16384: ()}
    path = completed_manifest(monkeypatch, tmp_path, flips, {8192: 362, 10240: 362, 16384: 365},
                              {c: True for c in flips}, completed=tuple(flips))
    result = target.validate(path)
    assert result["qualified"] is True
    assert result["single_capture_sampling_caveat"] == CAVEAT
    assert result["evidence_captures_per_context"] == 1
    assert all(row["evidence_captures_per_context"] == 1 for row in result["contexts"])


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
    lambda m: m["contexts"][0].update(capture_board=target.TARGET_BOARD),
    lambda m: m["contexts"][0].update(capture_boot_id="cfedbfc6"),
    lambda m: m["contexts"][0].pop("capture_board"),
    lambda m: m["contexts"][0].pop("capture_boot_id"),
    lambda m: m["contexts"][0].update(consensus_k=3),
    lambda m: m["contexts"][0].update(per_capture_counts=[365, 365, 365]),
    lambda m: m["gate"].update(evidence_captures_per_context=3),
    lambda m: m["gate"].pop("evidence_captures_per_context"),
    lambda m: m["gate"].update(consensus={"k": 3, "rule": "per-step mode"}),
    lambda m: m["gate"].update(operator=">"),
    lambda m: m["gate"].update(threshold=361),
    lambda m: m["gate"].update(of=364),
    lambda m: m["gate"]["report_only"].append("forced_top1_agreement_count"),
    lambda m: m["gate"].update(minimum_full_vocabulary_logit_cosine={"operator": ">", "threshold": 0.99}),
    lambda m: m.update(schema="camera-agent-release.v1"),
    lambda m: m.update(schema="camera-agent-release.v2"),
    lambda m: m.update(schema="camera-agent-release.v2.1"),
    lambda m: m.update(long_history_status="PASS"),
    lambda m: m.update(checkpoint_sha256="0" * 64),
    lambda m: m.update(stock_release="v0.2.0"),
    lambda m: m["golden"].update(path="../cpu_short_prompt_golden.json"),
])
def test_false_claims_and_contract_mutations_refused(draft, mutation):
    mutate(draft, mutation)
    with pytest.raises((ValueError, KeyError)):
        target.validate(draft, check_only=True)


@pytest.mark.parametrize("schema,message", [
    ("camera-agent-release.v1", "v1 release manifest is refused; no upgrade path"),
    ("camera-agent-release.v2", "v2 release manifest is refused for v3 and has no upgrade path"),
    ("camera-agent-release.v2.1", "v2.1 release manifest is refused for v3 and has no upgrade path"),
])
def test_v1_v2_and_v2_1_release_manifests_have_no_upgrade_path(draft, schema, message):
    mutate(draft, lambda m: m.update(schema=schema))
    with pytest.raises(ValueError, match=message):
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
    assert result["forced_top1_agreement_count"] == result["forced_steps"] == steps
    assert result["report"]["minimum_logit_cosine"] == value
    assert "numeric_strict_gt_pass" not in result and "numeric_strict_gt_pass" not in result["report"]
    assert result["report"]["free_text_exact"] and result["report"]["free_token_ids_exact"]


def test_forced_top1_count_is_per_golden_step_and_ignores_free_arm():
    case = case_report(disagreements=3)
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    # Free-arm divergence changes report flags only, never the forced count.
    case["generated_ids"][0] += 1
    case["free_aligned_cosines"] = [1.0]
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 3
    assert not result["report"]["free_token_ids_exact"]


def test_free_text_metric_independent_from_tokens():
    case = case_report()
    case["generated_text"] += " "
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"]
    assert result["report"]["free_token_ids_exact"] and not result["report"]["free_text_exact"]


def test_no_cross_prefix_free_cosines():
    case = case_report()
    case["generated_ids"][0] += 1
    with pytest.raises(ValueError, match="step count"):
        compare(case)
    case["free_aligned_cosines"] = [1.0]
    result = compare(case)
    assert not result["report"]["free_token_ids_exact"]


def test_missing_forced_device_top1_field_refused():
    case = case_report()
    del case["forced_device_top1_token_ids"]
    with pytest.raises(ValueError, match="fields drift"):
        compare(case)


def test_per_capture_consensus_fields_are_not_accepted_in_a_v3_case():
    """v2.1's per-capture free outputs are not a v3 case field; a relabelled case is refused."""
    case = case_report()
    case["free_outputs_per_capture"] = [{"generated_text": case["generated_text"]}]
    with pytest.raises(ValueError, match="comparison case: fields drift"):
        compare(case)


@pytest.mark.parametrize("edit", [
    lambda ids: ids[:-1],
    lambda ids: ids + [ids[-1]],
    lambda ids: [],
    lambda ids: [True] + ids[1:],
    lambda ids: [-1] + ids[1:],
    lambda ids: [130560] + ids[1:],
    lambda ids: [1.0] + ids[1:],
    lambda ids: None,
    # A `null` decision was the v2.1 consensus "unstable step"; one capture always decided.
    lambda ids: [None] + ids[1:],
    lambda ids: ["null"] + ids[1:],
])
def test_forced_top1_count_or_type_drift_refused(edit):
    case = case_report()
    case["forced_device_top1_token_ids"] = edit(case["forced_device_top1_token_ids"])
    with pytest.raises(ValueError, match="forced device top-1"):
        compare(case)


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
    passed, count, rows, capture = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert passed is True and count == 365 and len(rows) == 11
    assert sum(row["forced_steps"] for row in rows) == 365
    assert capture == CAPTURE
    report["cases"][0]["forced_cosines"][0] = 0.5  # cosine is reported, never gated
    report["cases"][1]["generated_text"] += "!"
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)
    audit["comparison_sha256"] = "wrong"
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    audit["comparison_sha256"] = "synthetic-report-test-only"
    audit["capture"]["boot_id"] = "another-boot"
    with pytest.raises(ValueError, match="audit binding"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_comparison_count_claim_must_equal_the_recount(monkeypatch):
    for claim in (363, 365, 0):  # the honest recount for one flipped step is 364
        report = comparison_report(disagreements=(1,), count=claim)
        context = synthetic_context(monkeypatch, report, audit_receipt())
        with pytest.raises(ValueError, match="count claim differs from the recount"):
            target.completed_evidence(RELEASE, context, GOLDEN, {})
    for claim in (True, 366.0, "364", None, -1, 400):
        report = comparison_report(disagreements=(1,))
        report["forced_top1_agreement_count"] = claim
        context = synthetic_context(monkeypatch, report, audit_receipt())
        with pytest.raises(ValueError, match="agreement count type|count claim differs"):
            target.completed_evidence(RELEASE, context, GOLDEN, {})


@pytest.mark.parametrize("edit", [
    lambda a: a.pop("capture"),
    lambda a: a.update(capture=None),
    lambda a: a["capture"].pop("board_output_root_sha256"),
    lambda a: a["capture"].update(board_report_sha256="e" * 64),
    lambda a: a["capture"].update(board=dict(target.TARGET_BOARD, hostname="EulerPi")),
    lambda a: a.update(status="PASS_CONSENSUS_OF_3_INDEPENDENT_AUDITS"),
])
def test_audit_receipt_must_name_the_capture_it_certifies(monkeypatch, edit):
    """The receipt binds WHICH board capture was audited, not only which file it read."""
    report, audit = comparison_report(), audit_receipt()
    edit(audit)
    context = synthetic_context(monkeypatch, report, audit)
    with pytest.raises(ValueError, match="audit binding|independent audit receipt: fields drift"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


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
def test_cross_board_evidence_refused(monkeypatch, board):
    """Euler evidence is cross-board reference only; it can never qualify a release."""
    capture = dict(copy.deepcopy(CAPTURE), board=board)
    report = comparison_report(capture=capture)
    context = synthetic_context(monkeypatch, report, audit_receipt(capture=capture))
    with pytest.raises(ValueError, match="cross-board evidence"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_capture_boot_id_is_recorded_not_pinned(monkeypatch):
    """The target board reboots on its own: any boot id is evidence, none is pinned."""
    for boot_id in ("9f0c", "cfedbfc6-ba03-47e1-98d1-75fb8d56a37e", "2b71"):
        capture = dict(copy.deepcopy(CAPTURE), boot_id=boot_id)
        report = comparison_report(capture=capture)
        context = synthetic_context(monkeypatch, report, audit_receipt(capture=capture))
        passed, count, _rows, recorded = target.completed_evidence(RELEASE, context, GOLDEN, {})
        assert (passed, count) == (True, 365) and recorded["boot_id"] == boot_id


def test_bench_lock_tag_may_be_null(monkeypatch):
    capture = dict(copy.deepcopy(CAPTURE), bench_lock_tag=None)
    report = comparison_report(capture=capture)
    context = synthetic_context(monkeypatch, report, audit_receipt(capture=capture))
    assert target.completed_evidence(RELEASE, context, GOLDEN, {})[:2] == (True, 365)


@pytest.mark.parametrize("edit,message", [
    (lambda c: c.pop("bench_lock_tag"), "capture: fields drift"),
    (lambda c: c.pop("raw_audit_sha256"), "capture: fields drift"),
    (lambda c: c.update(extra=1), "capture: fields drift"),
    (lambda c: c.update(capture_sessions=[]), "capture: fields drift"),
    (lambda c: c["board"].update(boot_id="x"), "capture board: fields drift"),
    (lambda c: c.update(board="orangepiaifly"), "capture board: fields drift"),
    (lambda c: c["board"].update(hostname=""), "capture identity: board fields"),
    (lambda c: c["board"].update(hostname=None), "capture identity: board fields"),
    (lambda c: c.update(board_report_sha256="deadbeef"), "capture identity: board_report_sha256"),
    (lambda c: c.update(board_report_sha256="A" * 64), "capture identity: board_report_sha256"),
    (lambda c: c.update(board_output_root_sha256=None), "capture identity: board_output_root_sha256"),
    (lambda c: c.update(board_output_root_sha256="/root/x/strict11"), "capture identity: board_output_root_sha256"),
    (lambda c: c.update(raw_audit_sha256=1), "capture identity: raw_audit_sha256"),
    (lambda c: c.update(boot_id=""), "capture identity: boot id"),
    (lambda c: c.update(boot_id=2), "capture identity: boot id"),
    (lambda c: c.update(bench_lock_tag=""), "capture identity: bench lease tag"),
    (lambda c: c.update(bench_lock_tag=7), "capture identity: bench lease tag"),
])
def test_malformed_capture_refused(monkeypatch, edit, message):
    capture = copy.deepcopy(CAPTURE)
    edit(capture)
    report = comparison_report(capture=capture)
    context = synthetic_context(monkeypatch, report, audit_receipt(capture=capture))
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


@pytest.mark.parametrize("disagreements,count,expected", [
    ((3,), 362, True), ((4,), 361, False), ((2, 1), 362, True), ((2, 2), 361, False),
    ((0,), 365, True), ((1, 1, 1), 362, True), ((1, 1, 1, 1), 361, False),
    ((1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), 354, False),
])
def test_context_qualifies_at_362_and_fails_at_361(monkeypatch, disagreements, count, expected):
    """Boundary on the single capture's agreement count: 362 qualifies, 361 does not."""
    report = comparison_report(disagreements=disagreements)
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, measured, rows, _capture = target.completed_evidence(RELEASE, context, GOLDEN, {})
    assert (passed, measured) == (expected, count)
    assert sum(row["forced_top1_agreement_count"] for row in rows) == count


@pytest.mark.parametrize("schema,message", [
    ("camera-agent-context-comparison.v1", "v1 comparison evidence is refused"),
    ("camera-agent-context-comparison.v2", "v2 comparison is refused for v3"),
    ("camera-agent-context-comparison.v2.1", "v2.1 consensus comparison is refused for v3"),
])
def test_v1_v2_and_v2_1_comparisons_refused(monkeypatch, schema, message):
    report = comparison_report()
    report["schema"] = schema
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})


def test_v2_1_consensus_projection_cannot_be_relabelled_as_v3(monkeypatch):
    """A K=3 consensus payload has no upgrade path: its nulls and per-capture blocks are not v3 evidence."""
    report = comparison_report()
    report["schema"] = "camera-agent-context-comparison.v2.1"
    report["consensus"] = {"k": 3, "per_capture_counts": [365, 365, 365]}
    del report["capture"]
    report["cases"][0]["forced_device_top1_token_ids"][0] = None
    context = synthetic_context(monkeypatch, report, audit_receipt())
    with pytest.raises(ValueError, match="v2.1 consensus comparison is refused for v3"):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    # Relabelling the schema string is not an upgrade path either: the capture block is required.
    report["schema"] = target.COMPARISON_SCHEMA
    with pytest.raises(ValueError, match="comparison: fields drift"):
        target.completed_evidence(RELEASE, synthetic_context(monkeypatch, report, audit_receipt()), GOLDEN, {})


@pytest.mark.parametrize("schema,message", [
    ("camera-agent-context-audit.v1", "v1 audit receipt is refused"),
    ("camera-agent-context-audit.v2", "v2 audit receipt is refused for v3"),
    ("camera-agent-context-audit.v2.1", "v2.1 consensus audit receipt is refused for v3"),
])
def test_v1_v2_and_v2_1_audit_receipts_refused(monkeypatch, schema, message):
    audit = audit_receipt()
    audit["schema"] = schema
    context = synthetic_context(monkeypatch, comparison_report(), audit)
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, context, GOLDEN, {})
    stripped = {"schema": schema, "status": "PASS_INDEPENDENT_AUDIT", "comparison_sha256": "synthetic-report-test-only"}
    with pytest.raises(ValueError, match=message):
        target.completed_evidence(RELEASE, synthetic_context(monkeypatch, comparison_report(), stripped), GOLDEN, {})


def completed_manifest(monkeypatch, tmp_path, disagreements, claims, qualified, completed=(8192,),
                       capture_claims=None):
    """Whole-manifest validation with synthetic evidence; no dummy OM is written."""
    objects = {}
    manifest = json.loads(json.dumps(MANIFEST))
    for row in manifest["contexts"]:
        context = row["context_tokens"]
        if context not in completed:
            continue
        capture = dict(copy.deepcopy(CAPTURE), bench_lock_tag=f"camera-ctx{context}-capture",
                       board_output_root_sha256=hashlib.sha256(f"/root/x/strict11-ctx{context}".encode()).hexdigest())
        report = comparison_report(context, "synthetic-test-only", disagreements[context], capture)
        objects[f"evidence/ctx{context}/comparison.json"] = report
        objects[f"evidence/ctx{context}/independent-audit.json"] = audit_receipt(f"synthetic-report-{context}", capture)
        claimed = {"capture_board": capture["board"], "capture_boot_id": capture["boot_id"]}
        row.update(camera_om_status="AVAILABLE", camera_om={
            "role": "decode", "context_tokens": context, "checkpoint_sha256": target.CHECKPOINT_SHA,
            "file": {"path": f"models/ctx{context}/decode.om", "bytes": 1, "sha256": "synthetic-test-only"}},
            test_status="COMPLETED", test_evidence={
                "comparison": {"path": f"evidence/ctx{context}/comparison.json", "bytes": 1,
                               "sha256": f"synthetic-report-{context}"},
                "independent_audit": {"path": f"evidence/ctx{context}/independent-audit.json", "bytes": 1,
                                      "sha256": f"synthetic-audit-{context}"}},
            qualified=qualified[context], forced_top1_agreement_count=claims[context],
            **(claimed if capture_claims is None else capture_claims[context]))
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
    assert result["contexts"][0]["capture_board"] == target.TARGET_BOARD
    assert result["contexts"][0]["capture_boot_id"] == CAPTURE["boot_id"]
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(path)
    for claim, qualified in ((363, True), (361, True), (362, False), (361, False)):
        path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: claim}, {8192: qualified})
        with pytest.raises(ValueError, match="agreement claim|context qualification"):
            target.validate(path, check_only=True)


@pytest.mark.parametrize("claim", [
    {"capture_board": None, "capture_boot_id": CAPTURE["boot_id"]},
    {"capture_board": target.TARGET_BOARD, "capture_boot_id": None},
    {"capture_board": EULER_REFERENCE_BOARD, "capture_boot_id": CAPTURE["boot_id"]},
    {"capture_board": target.TARGET_BOARD, "capture_boot_id": "some-other-boot"},
])
def test_manifest_capture_identity_claim_must_equal_the_evidence(monkeypatch, tmp_path, claim):
    """The row records the ONE capture the count came from; it may not describe a different one."""
    path = completed_manifest(monkeypatch, tmp_path, {8192: (3,)}, {8192: 362}, {8192: True},
                              capture_claims={8192: claim})
    with pytest.raises(ValueError, match="capture board claim|capture boot id claim"):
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
    assert result["status"] == "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V3_SINGLE_CAPTURE"
    assert result["qualified"] is True
    assert [r["forced_top1_agreement_count"] for r in result["contexts"]] == [362, 362, 365]
    assert result["raw_logits_recomputed"] is False and result["camera_dispatch_allowed"] is False
    flips[16384] = (2, 2)
    with pytest.raises(ValueError, match="context qualification"):
        target.validate(completed_manifest(monkeypatch, tmp_path, flips, {**claims, 16384: 361}, qualified,
                                           completed=tuple(flips)))


def test_one_failing_context_blocks_the_release(monkeypatch, tmp_path):
    """A release qualifies only when all three contexts do; the honest label is refusal."""
    flips = {8192: (3,), 10240: (1, 2), 16384: (4,)}
    claims = {8192: 362, 10240: 362, 16384: 361}
    qualified = {8192: True, 10240: True, 16384: False}
    path = completed_manifest(monkeypatch, tmp_path, flips, claims, qualified, completed=tuple(flips))
    result = target.validate(path, check_only=True)
    assert result["qualified"] is False and [r["qualified"] for r in result["contexts"]] == [True, True, False]
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        target.validate(path)


def test_eos_decision_is_a_counted_forced_step(monkeypatch, draft):
    """The last golden step is the EOS decision; a device disagreement there must count."""
    report = comparison_report()
    eos_steps = 0
    for case in report["cases"][:4]:
        ids = case["forced_device_top1_token_ids"]
        assert ids[-1] in (1, 130073)  # golden ends with EOS
        ids[-1] = (ids[-1] + 7) % 130560
        eos_steps += 1
    report["forced_top1_agreement_count"] = recount(report["cases"])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, rows, _capture = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 365 - eos_steps == 361 and passed is False
    assert [r["forced_top1_agreement_count"] for r in rows][:4] == [len(GOLDEN["cases"][i]["generated_ids"]) - 1 for i in range(4)]
    report["cases"][3]["forced_device_top1_token_ids"][-1] = GOLDEN["cases"][3]["generated_ids"][-1]
    report["forced_top1_agreement_count"] = recount(report["cases"])
    context = synthetic_context(monkeypatch, report, audit_receipt())
    passed, count, _, _ = target.completed_evidence(Path("."), context, GOLDEN, {})
    assert count == 362 and passed is True


def test_eos_step_disagreement_is_a_miss_at_case_level():
    """The last golden id of a case IS its EOS decision; a flip there costs one step."""
    golden_ids = GOLDEN["cases"][0]["generated_ids"]
    case = case_report()
    assert case["forced_device_top1_token_ids"][-1] == golden_ids[-1] == 130073
    case["forced_device_top1_token_ids"][-1] = (golden_ids[-1] + 7) % 130560
    result = compare(case)
    assert result["forced_top1_agreement_count"] == result["forced_steps"] - 1
    # The free arm is untouched: only the forced EOS decision moved, and it still counts.
    assert result["report"]["free_token_ids_exact"] and result["report"]["free_eos_exact"]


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
