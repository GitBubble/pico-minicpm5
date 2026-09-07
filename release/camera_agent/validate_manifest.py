#!/usr/bin/env python3
"""Validate portable camera evidence; default refuses an unqualified release.

This is a manifest/evidence gate, not a model runner or raw-logit recomputation.
Completed comparisons require a separately hash-bound independent audit.

Release gate v2: for every context configuration, the device's forced-prefix
top-1 decision must agree with the original HF CPU FP32 golden greedy token on
at least 362 of the 365 recorded decisions (EOS decisions included). Cosines
and free-text exactness are validated structurally and reported; they never
decide qualification. v1 evidence has no upgrade path and is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

GOLDEN_SHA = "d135a7f822197a55c3e0cd6044293f51dbf5ae9f5e6f5f05f5acd3c92e15720c"
SOURCE_SHA = "78cd9e451ea1218a33fbbdb0d223ce17562bbadee0e659e2b7f34cf41cc0e308"
CHECKPOINT_SHA = "ccdd9b95fb16c6d880c165a0bcaf3899210db38dda396762b5b452fef648af8e"
SCOPE = "short_prompt_camera11_on_context_configuration"
SCHEMA = "camera-agent-release.v2"
COMPARISON_SCHEMA = "camera-agent-context-comparison.v2"
AUDIT_SCHEMA = "camera-agent-context-audit.v2"
CONTEXTS = (8192, 10240, 16384)
VOCABULARY = 130560
EOS_TOKENS = (1, 130073)
FORCED_STEPS = 365
TOP1_THRESHOLD = 362
GATE = {
    "id": "forced_top1_agreement.v2",
    "criterion": "forced_top1_agreement_count",
    "operator": ">=",
    "threshold": TOP1_THRESHOLD,
    "of": FORCED_STEPS,
    "reference": "original_hf_cpu_fp32_golden_greedy_token",
    "numeric_mode": "forced",
    "include_eos_decision": True,
    "same_full_input_prefix_required": True,
    "report_only": ["forced_cosines", "free_aligned_cosines", "free_text_exact",
                    "free_token_ids_exact", "free_eos_exact", "free_finish_reason_exact"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected.split()), f"{label}: fields drift")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def ids_sha(ids):
    return digest(json.dumps(ids, separators=(",", ":")).encode())


def read_json(payload):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(payload, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def file_hash(path):
    hasher, count = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
            count += len(block)
    return count, hasher.hexdigest()


def bound(root, record, ledger, load=True):
    keys(record, "path bytes sha256", "file record")
    raw = record["path"]
    require(isinstance(raw, str) and "\\" not in raw and ":" not in raw, "nonportable path")
    relative = PurePosixPath(raw)
    require(raw and not relative.is_absolute() and ".." not in relative.parts
            and relative.as_posix() == raw, "unsafe relative path")
    path = root.joinpath(*relative.parts)
    require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
            and path.is_file(), "missing/escaping artifact")
    require(type(record["bytes"]) is int and record["bytes"] > 0, "invalid artifact byte count")
    require(file_hash(path) == (record["bytes"], record["sha256"]), "artifact SHA/size mismatch")
    require(ledger.setdefault(path, record) == record, "artifact binding changed")
    if not load:
        return None
    payload = path.read_bytes()
    require(len(payload) == record["bytes"] and digest(payload) == record["sha256"], "artifact read drift")
    return payload


def cosine_values(values, count):
    require(isinstance(values, list) and len(values) == count, "cosine step count drift")
    require(all(type(v) in (int, float) and math.isfinite(v) and -1 <= v <= 1 + 1e-12
                for v in values), "invalid cosine")
    return values


def token_ids(values, label):
    require(isinstance(values, list) and values and len(values) <= 128
            and all(type(t) is int and 0 <= t < VOCABULARY for t in values), f"invalid {label}")
    return values


def compare_case(case, golden):
    """Count forced top-1 agreements against the golden; everything else is report."""
    keys(case, "sequence input_ids_sha256 generated_text generated_ids finish_reason eos_token_id "
               "forced_device_top1_token_ids forced_cosines free_aligned_cosines", "comparison case")
    require(type(case["sequence"]) is int and case["sequence"] == golden["sequence"]
            and case["input_ids_sha256"] == ids_sha(golden["input_ids"]), "wrong complete input prefix")
    ids, reference = token_ids(case["generated_ids"], "generated tokens"), golden["generated_ids"]
    require(isinstance(case["generated_text"], str) and case["finish_reason"] in ("stop", "length"), "invalid free output")
    eos = ids[-1] if ids[-1] in EOS_TOKENS else None
    require(not any(t in EOS_TOKENS for t in ids[:-1])
            and case["eos_token_id"] == eos
            and (case["finish_reason"] == "stop") == (eos is not None), "EOS evidence mismatch")
    # One device decision per golden generation step, including the EOS decision;
    # the device chose under the golden's own full input prefix (teacher forcing).
    top1 = token_ids(case["forced_device_top1_token_ids"], "forced device top-1 tokens")
    require(len(top1) == len(reference), "forced device top-1 decision count drift")
    common = 0
    for actual, expected in zip(ids, reference):
        if actual != expected:
            break
        common += 1
    aligned = min(len(ids), len(reference), common + 1)
    forced = cosine_values(case["forced_cosines"], len(reference))
    free = cosine_values(case["free_aligned_cosines"], aligned)
    return {
        "forced_top1_agreement_count": sum(a == b for a, b in zip(top1, reference)),
        "forced_steps": len(reference),
        "report": {
            "minimum_logit_cosine": min(forced + free),
            "free_text_exact": case["generated_text"] == golden["generated_text"],
            "free_token_ids_exact": ids == reference,
            "free_eos_exact": eos == golden["eos"]["token_id"],
            "free_finish_reason_exact": case["finish_reason"] == golden["finish_reason"],
        },
    }


def completed_evidence(root, context, golden, ledger):
    evidence = context["test_evidence"]
    keys(evidence, "comparison independent_audit", "test evidence")
    report = read_json(bound(root, evidence["comparison"], ledger))
    audit = read_json(bound(root, evidence["independent_audit"], ledger))
    require(isinstance(report, dict) and report.get("schema") != "camera-agent-context-comparison.v1",
            "v1 comparison evidence is refused: it carries no per-step device top-1 decisions "
            "and has no upgrade path; re-audit the raw capture with the v2 auditor")
    keys(report, "schema completed context_tokens checkpoint_sha256 golden_sha256 decode_sha256 reference_scope input_contract_sha256 cases", "comparison")
    require(report["schema"] == COMPARISON_SCHEMA and report["completed"] is True, "incomplete comparison")
    require(report["context_tokens"] == context["context_tokens"]
            and report["checkpoint_sha256"] == CHECKPOINT_SHA
            and report["golden_sha256"] == GOLDEN_SHA
            and report["decode_sha256"] == context["camera_om"]["file"]["sha256"]
            and report["reference_scope"] == SCOPE
            and report["input_contract_sha256"] == digest(json.dumps(golden["input_contract"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()),
            "comparison identity/reference contract mismatch")
    require(isinstance(audit, dict) and audit.get("schema") != "camera-agent-context-audit.v1",
            "v1 audit receipt is refused: a v2 comparison needs a v2 independent audit receipt")
    keys(audit, "schema status comparison_sha256", "independent audit")
    require(audit == {"schema": AUDIT_SCHEMA, "status": "PASS_INDEPENDENT_AUDIT",
                      "comparison_sha256": evidence["comparison"]["sha256"]}, "independent audit binding failed")
    require(isinstance(report["cases"], list) and len(report["cases"]) == 11, "need all 11 cases")
    rows = [compare_case(a, b) for a, b in zip(report["cases"], golden["cases"])]
    require(sum(row["forced_steps"] for row in rows) == FORCED_STEPS, "forced decision roster is not 365 steps")
    count = sum(row["forced_top1_agreement_count"] for row in rows)
    return count >= TOP1_THRESHOLD, count, rows


def validate(path, check_only=False):
    path = Path(path).resolve(strict=True)
    root, ledger = path.parent, {}
    payload = path.read_bytes()
    manifest = read_json(payload)
    keys(manifest, "schema release checkpoint_sha256 qualification_scope qualified long_history_status golden gate contexts", "manifest")
    require(manifest["schema"] != "camera-agent-release.v1", "v1 release manifest is refused; no upgrade path")
    require(manifest["schema"] == SCHEMA and manifest["release"] == "camera_agent"
            and manifest["checkpoint_sha256"] == CHECKPOINT_SHA and manifest["qualification_scope"] == SCOPE,
            "release identity/scope mismatch")
    require(manifest["long_history_status"] == "NOT_TESTED" and manifest["gate"] == GATE, "qualification gate/scope drift")
    require(manifest["golden"] == {"path": "cpu_short_prompt_golden.json", "bytes": 114449,
                                   "sha256": GOLDEN_SHA}, "golden identity drift")
    golden = read_json(bound(root, manifest["golden"], ledger))
    require(golden["source_report"]["sha256"] == SOURCE_SHA
            and golden["scope"] == "SHORT_PROMPT_ORIGINAL_HF_CPU"
            and golden["not_long_history_golden"] is True and len(golden["cases"]) == 11
            and sum(len(case["generated_ids"]) for case in golden["cases"]) == FORCED_STEPS,
            "short reference scope drift")
    contexts = manifest["contexts"]
    require(isinstance(contexts, list) and [c["context_tokens"] for c in contexts] == list(CONTEXTS), "context roster drift")
    results = []
    for context in contexts:
        keys(context, "context_tokens camera_om_status camera_om test_status test_evidence qualified "
                      "forced_top1_agreement_count forced_top1_threshold", "context")
        require(context["forced_top1_threshold"] == TOP1_THRESHOLD, "per-context threshold drift")
        passed, count, rows = False, None, []
        if context["camera_om_status"] == "MISSING_CAMERA_OM":
            require(context["camera_om"] is None and context["test_status"] == "NOT_TESTED"
                    and context["test_evidence"] is None, "missing OM cannot have completed evidence")
        else:
            require(context["camera_om_status"] == "AVAILABLE", "unknown camera OM status")
            om = context["camera_om"]
            keys(om, "role context_tokens checkpoint_sha256 file", "camera OM")
            require(om["role"] == "decode" and om["context_tokens"] == context["context_tokens"]
                    and om["checkpoint_sha256"] == CHECKPOINT_SHA and isinstance(om["file"], dict)
                    and isinstance(om["file"].get("path"), str) and om["file"]["path"].endswith(".om"),
                    "camera decode identity mismatch; stock OM is not interchangeable")
            bound(root, om["file"], ledger, load=False)
            if context["test_status"] == "NOT_TESTED":
                require(context["test_evidence"] is None, "untested context has evidence")
            else:
                require(context["test_status"] == "COMPLETED", "unknown test status")
                passed, count, rows = completed_evidence(root, context, golden, ledger)
        claimed = context["forced_top1_agreement_count"]
        require(type(claimed) is type(count) and claimed == count, "unsupported forced top-1 agreement claim")
        require(type(context["qualified"]) is bool and context["qualified"] == passed, "unsupported context qualification")
        results.append({"context_tokens": context["context_tokens"], "qualified": passed,
                        "forced_top1_agreement_count": count, "forced_top1_threshold": TOP1_THRESHOLD, "cases": rows})
    qualified = all(row["qualified"] for row in results)
    require(type(manifest["qualified"]) is bool and manifest["qualified"] == qualified, "unsupported release qualification")
    for artifact, record in list(ledger.items()):
        require(file_hash(artifact) == (record["bytes"], record["sha256"]), "bound artifact changed during validation")
    require(path.read_bytes() == payload, "manifest changed during validation")
    require(check_only or qualified, "NOT_QUALIFIED: camera OM or completed passing evidence missing")
    return {"status": "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V2" if qualified else "VALID_UNQUALIFIED_MANIFEST",
            "qualified": qualified, "gate": GATE["id"], "forced_top1_threshold": TOP1_THRESHOLD,
            "long_history_status": "NOT_TESTED", "contexts": results,
            "raw_logits_recomputed": False, "camera_dispatch_allowed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--check-only", action="store_true", help="allow structurally valid pending/failed evidence")
    args = parser.parse_args(argv)
    try:
        result = validate(args.manifest, args.check_only)
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError) as error:
        print(json.dumps({"status": "REJECTED", "qualified": False, "error": str(error)}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
