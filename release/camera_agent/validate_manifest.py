#!/usr/bin/env python3
"""Validate portable camera evidence; default refuses an unqualified release.

This is a manifest/evidence gate, not a model runner or raw-logit recomputation.
Completed comparisons require a separately hash-bound independent raw-audit receipt.

Release gate v3: for every context configuration the evidence is ONE complete
strict11 capture on the pinned target board, independently raw-audited and
projected to a portable comparison that carries the 365 per-step device top-1
decisions. At each of those 365 golden generation steps (EOS decisions included)
the device's forced-prefix top-1 decision is compared with the original HF CPU
FP32 golden greedy token; the configuration qualifies when at least 362 agree.
Cosines and free-text exactness are validated structurally and reported; they
never decide qualification. v1, v2 and v2.1 evidence have no upgrade path and
are refused by name.

The capture must come from the one pinned target board (TARGET_BOARD);
cross-board evidence is refused here rather than only in the payload preparer,
because this file is what a third party runs on the published payload.

HONESTY, NOT A FOOTNOTE: the target board is characterized NON-DETERMINISTIC on
byte-identical input (lane-15 +-1 codes in the layer-6 attention Vector stage).
One capture's agreement count is therefore ONE SAMPLE of a distribution, not a
reproducible number. The release gate record must carry the
`single_capture_sampling_caveat` block verbatim; this validator refuses a
manifest that drops or edits it, and repeats it in its own verdict so no
consumer can read the count without the caveat attached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

GOLDEN_SHA = "d135a7f822197a55c3e0cd6044293f51dbf5ae9f5e6f5f05f5acd3c92e15720c"
SOURCE_SHA = "78cd9e451ea1218a33fbbdb0d223ce17562bbadee0e659e2b7f34cf41cc0e308"
CHECKPOINT_SHA = "ccdd9b95fb16c6d880c165a0bcaf3899210db38dda396762b5b452fef648af8e"
SCOPE = "short_prompt_camera11_on_context_configuration"
SCHEMA = "camera-agent-release.v3"
COMPARISON_SCHEMA = "camera-agent-context-comparison.v3"
AUDIT_SCHEMA = "camera-agent-context-audit.v3"
AUDIT_STATUS = "PASS_INDEPENDENT_RAW_AUDIT"
CONTEXTS = (8192, 10240, 16384)
VOCABULARY = 130560
EOS_TOKENS = (1, 130073)
FORCED_STEPS = 365
TOP1_THRESHOLD = 362
CAPTURES_PER_CONTEXT = 1
# The one board the release is qualified on. The capture's boot id is recorded,
# never pinned (the board reboots on its own); this stable identity is pinned.
# The Euler SS928 demo board is a cross-board reference and can never stand in.
TARGET_BOARD = {
    "machine_id": "a3855d88c48740f78f64d2e8817c1a5c",
    "hostname": "orangepiaifly",
    "device_tree_model": "Orange Pi Ai Fly eMMC",
}
CAPTURE_KEYS = "board boot_id board_report_sha256 board_output_root_sha256 bench_lock_tag raw_audit_sha256"
CAPTURE_SHA_FIELDS = ("board_report_sha256", "board_output_root_sha256", "raw_audit_sha256")
CROSS_BOARD_REFUSAL = (
    "capture board is not the pinned target board "
    f"({TARGET_BOARD['machine_id']} / {TARGET_BOARD['hostname']} / {TARGET_BOARD['device_tree_model']}): "
    "cross-board evidence, including the Euler SS928 demo board, is reference only and is refused")
# Board non-determinism characterization. These live in the gate working
# directory, are pinned here by digest and are deliberately NOT bundled: the
# caveat has to survive as a claim a reader can go and check.
CHARACTERIZATION_ARTIFACTS = [
    {"path": "reports/orangepi-l6-repeatability-phase1-verdict-r1-20260908.json", "bytes": 11185,
     "sha256": "23f172f921f00cdc4912fa1baa10ae1e28f1e6e577a18370427d09def7c40c51"},
    {"path": "reports/orangepi-l6-phase1b-d1-r1-20260908.json", "bytes": 28759,
     "sha256": "44b68bb24620e6a65e11a713f0ce56a2e7da740bda9a7e16eed27ba756d51035"},
    {"path": "ORANGEPI_LANE15_VECTOR_NONDETERMINISM_REPORT_20260908.md", "bytes": 67309,
     "sha256": "d55dcbe7fa6e7afe98078cf995cf82b80c3468cd0e7d32b241678336d1ea70a8"},
]
SINGLE_CAPTURE_SAMPLING_CAVEAT = {
    "evidence_captures_per_context": CAPTURES_PER_CONTEXT,
    "device_repeatability": "characterized non-deterministic",
    "what_varies": ("the same fixed-input decode does not return byte-identical results on the target board: "
                    "in the layer-6 attention Vector stage upstream of the softmax (L6_scale or L6_mask_add) "
                    "every drifting element has index congruent to 15 mod 16 and flips by exactly +-1 code, on "
                    "all 16 rows and on byte-identical input; the Cube MatMul output feeding that stage is "
                    "byte-stable, while the softmax output and the layer hidden state are not, so individual "
                    "per-step top-1 decisions can differ between runs of the same capture"),
    "count_is_one_sample": True,
    "reproducibility": ("forced_top1_agreement_count is ONE SAMPLE of a non-deterministic device, not a "
                        "reproducible number: re-running the same capture on the same board with the same "
                        "inputs may return a different count. Never quote it as reproducible."),
    "characterization_artifacts": CHARACTERIZATION_ARTIFACTS,
    "characterization_artifacts_location": "gate working directory; pinned here by digest, not bundled in this payload",
}
GATE = {
    "id": "forced_top1_agreement.v3",
    "criterion": "forced_top1_agreement_count",
    "operator": ">=",
    "threshold": TOP1_THRESHOLD,
    "of": FORCED_STEPS,
    "reference": "original_hf_cpu_fp32_golden_greedy_token",
    "numeric_mode": "forced",
    "include_eos_decision": True,
    "same_full_input_prefix_required": True,
    "evidence_captures_per_context": CAPTURES_PER_CONTEXT,
    "single_capture_sampling_caveat": SINGLE_CAPTURE_SAMPLING_CAVEAT,
    "report_only": ["forced_cosines", "free_aligned_cosines", "free_text_exact",
                    "free_token_ids_exact", "free_eos_exact", "free_finish_reason_exact"],
}
REFUSED_MANIFESTS = {
    "camera-agent-release.v1": "v1 release manifest is refused; no upgrade path",
    "camera-agent-release.v2": "v2 release manifest is refused for v3 and has no upgrade path: v2 pinned no capture "
                               "board and carried no single-capture sampling caveat; re-issue the manifest as v3",
    "camera-agent-release.v2.1": "v2.1 release manifest is refused for v3 and has no upgrade path: it labels its "
                                 "evidence a K=3 consensus of three independent captures, which one capture is not; "
                                 "re-issue the manifest as v3",
}
REFUSED_COMPARISONS = {
    "camera-agent-context-comparison.v1": "v1 comparison evidence is refused: it carries no per-step device top-1 "
                                          "decisions and has no upgrade path; re-audit the raw capture with the v3 auditor",
    "camera-agent-context-comparison.v2": "v2 comparison is refused for v3 and has no upgrade path: it binds no "
                                          "capture board or capture session; re-project the raw capture with the v3 tool",
    "camera-agent-context-comparison.v2.1": "v2.1 consensus comparison is refused for v3 and has no upgrade path: its "
                                            "per-step decisions are a 2-of-3 mode of three captures, not one capture's "
                                            "decisions, and its nulls have no meaning under v3",
}
REFUSED_RECEIPTS = {
    "camera-agent-context-audit.v1": "v1 audit receipt is refused: a v3 comparison needs a v3 independent raw-audit receipt",
    "camera-agent-context-audit.v2": "v2 audit receipt is refused for v3: it names no capture, so it cannot say WHICH "
                                     "board capture was audited; no upgrade path",
    "camera-agent-context-audit.v2.1": "v2.1 consensus audit receipt is refused for v3: it certifies three captures "
                                       "projected into a consensus, not the one capture v3 ships; no upgrade path",
}
MISSING_CAVEAT_REFUSAL = (
    "the release gate record must carry the single_capture_sampling_caveat block: one capture per context is ONE "
    "SAMPLE of a device characterized non-deterministic, and a gate that omits the caveat mislabels its own evidence")
ALTERED_CAVEAT_REFUSAL = (
    "single_capture_sampling_caveat drift: the honesty block is pinned and must appear verbatim -- "
    "evidence_captures_per_context, device_repeatability, what varies, the sampling statement and the pinned "
    "characterization artifacts; it may not be softened, trimmed or re-worded")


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
    """Count this capture's forced top-1 agreements against the golden; everything else is report.

    One capture, so every one of the case's golden steps carries an actual
    device decision: there is no consensus mode and no `null` (unstable) step.
    """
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


def capture_block(report):
    """The ONE board capture session this comparison projects.

    `board` is pinned to the target board. Everything else is recorded, not
    pinned: the boot id (the board reboots on its own), the bench lease tag, the
    digest of the session's own board-side report.json, the digest of the
    board-side capture output root it wrote into, and the digest of the
    independent raw audit of that capture. Recording them is what lets a third
    party ask the payload preparer for THIS capture's raw data rather than for
    "a capture".
    """
    capture = report["capture"]
    keys(capture, CAPTURE_KEYS, "capture")
    board = capture["board"]
    keys(board, "machine_id hostname device_tree_model", "capture board")
    require(all(isinstance(value, str) and value for value in board.values()),
            "capture identity: board fields must be non-empty strings")
    for field in CAPTURE_SHA_FIELDS:
        require(isinstance(capture[field], str) and re.fullmatch("[a-f0-9]{64}", capture[field]),
                f"capture identity: {field} must be a lowercase SHA-256")
    require(isinstance(capture["boot_id"], str) and capture["boot_id"],
            "capture identity: boot id must be a non-empty string")
    require(capture["bench_lock_tag"] is None
            or (isinstance(capture["bench_lock_tag"], str) and capture["bench_lock_tag"]),
            "capture identity: bench lease tag must be a non-empty string or null")
    # The boot id is recorded and never pinned; the board is pinned.
    require(board == TARGET_BOARD, CROSS_BOARD_REFUSAL)
    return capture


def completed_evidence(root, context, golden, ledger):
    evidence = context["test_evidence"]
    keys(evidence, "comparison independent_audit", "test evidence")
    report = read_json(bound(root, evidence["comparison"], ledger))
    audit = read_json(bound(root, evidence["independent_audit"], ledger))
    require(isinstance(report, dict), "comparison is not an object")
    for schema, message in REFUSED_COMPARISONS.items():
        require(report.get("schema") != schema, message)
    keys(report, "schema completed context_tokens checkpoint_sha256 golden_sha256 decode_sha256 reference_scope "
                 "input_contract_sha256 cases capture forced_top1_agreement_count", "comparison")
    require(report["schema"] == COMPARISON_SCHEMA and report["completed"] is True, "incomplete comparison")
    require(report["context_tokens"] == context["context_tokens"]
            and report["checkpoint_sha256"] == CHECKPOINT_SHA
            and report["golden_sha256"] == GOLDEN_SHA
            and report["decode_sha256"] == context["camera_om"]["file"]["sha256"]
            and report["reference_scope"] == SCOPE
            and report["input_contract_sha256"] == digest(json.dumps(golden["input_contract"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()),
            "comparison identity/reference contract mismatch")
    capture = capture_block(report)
    require(isinstance(audit, dict), "audit receipt is not an object")
    for schema, message in REFUSED_RECEIPTS.items():
        require(audit.get("schema") != schema, message)
    # The receipt names WHICH capture it certifies -- that capture's board,
    # boot id, board-side report, board-side output root and raw-audit digest --
    # not only which file it read. It is still derived from that same file, so a
    # payload-only check cannot catch a comparison and receipt edited together;
    # catching that needs the raw capture chain this binding identifies.
    keys(audit, "schema status comparison_sha256 capture", "independent audit receipt")
    require(audit == {"schema": AUDIT_SCHEMA, "status": AUDIT_STATUS,
                      "comparison_sha256": evidence["comparison"]["sha256"],
                      "capture": capture}, "independent audit binding failed")
    require(isinstance(report["cases"], list) and len(report["cases"]) == 11, "need all 11 cases")
    rows = [compare_case(a, b) for a, b in zip(report["cases"], golden["cases"])]
    require(sum(row["forced_steps"] for row in rows) == FORCED_STEPS, "forced decision roster is not 365 steps")
    count = sum(row["forced_top1_agreement_count"] for row in rows)
    claimed = report["forced_top1_agreement_count"]
    require(type(claimed) is int and 0 <= claimed <= FORCED_STEPS, "comparison agreement count type")
    require(claimed == count, "comparison count claim differs from the recount")
    return count >= TOP1_THRESHOLD, count, rows, capture


def validate(path, check_only=False):
    path = Path(path).resolve(strict=True)
    root, ledger = path.parent, {}
    payload = path.read_bytes()
    manifest = read_json(payload)
    keys(manifest, "schema release checkpoint_sha256 qualification_scope qualified long_history_status golden gate contexts", "manifest")
    for schema, message in REFUSED_MANIFESTS.items():
        require(manifest["schema"] != schema, message)
    require(manifest["schema"] == SCHEMA and manifest["release"] == "camera_agent"
            and manifest["checkpoint_sha256"] == CHECKPOINT_SHA and manifest["qualification_scope"] == SCOPE,
            "release identity/scope mismatch")
    gate = manifest["gate"]
    # The honesty block is checked before the gate as a whole, so a manifest that
    # drops or softens it is refused by name rather than by a generic drift error.
    require(isinstance(gate, dict) and "single_capture_sampling_caveat" in gate, MISSING_CAVEAT_REFUSAL)
    require(gate["single_capture_sampling_caveat"] == SINGLE_CAPTURE_SAMPLING_CAVEAT, ALTERED_CAVEAT_REFUSAL)
    require(manifest["long_history_status"] == "NOT_TESTED" and gate == GATE, "qualification gate/scope drift")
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
                      "forced_top1_agreement_count forced_top1_threshold capture_board capture_boot_id", "context")
        require(context["forced_top1_threshold"] == TOP1_THRESHOLD, "per-context threshold drift")
        passed, count, rows, capture = False, None, [], None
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
                passed, count, rows, capture = completed_evidence(root, context, golden, ledger)
        claimed = context["forced_top1_agreement_count"]
        require(type(claimed) is type(count) and claimed == count, "unsupported forced top-1 agreement claim")
        # The capture identity is recorded in the manifest row too, so the public
        # index says which board and boot the single sample came from.
        board = None if capture is None else capture["board"]
        boot_id = None if capture is None else capture["boot_id"]
        require(context["capture_board"] == board, "unsupported capture board claim")
        require(context["capture_boot_id"] == boot_id, "unsupported capture boot id claim")
        require(type(context["qualified"]) is bool and context["qualified"] == passed, "unsupported context qualification")
        results.append({"context_tokens": context["context_tokens"], "qualified": passed,
                        "forced_top1_agreement_count": count, "forced_top1_threshold": TOP1_THRESHOLD,
                        "evidence_captures_per_context": CAPTURES_PER_CONTEXT,
                        "capture_board": board, "capture_boot_id": boot_id, "cases": rows})
    qualified = all(row["qualified"] for row in results)
    require(type(manifest["qualified"]) is bool and manifest["qualified"] == qualified, "unsupported release qualification")
    for artifact, record in list(ledger.items()):
        require(file_hash(artifact) == (record["bytes"], record["sha256"]), "bound artifact changed during validation")
    require(path.read_bytes() == payload, "manifest changed during validation")
    require(check_only or qualified, "NOT_QUALIFIED: camera OM or completed passing evidence missing")
    # The caveat travels with the verdict: the count is one sample of a
    # non-deterministic device and must never be read as reproducible.
    return {"status": "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V3_SINGLE_CAPTURE" if qualified else "VALID_UNQUALIFIED_MANIFEST",
            "qualified": qualified, "gate": GATE["id"], "forced_top1_threshold": TOP1_THRESHOLD,
            "evidence_captures_per_context": CAPTURES_PER_CONTEXT,
            "single_capture_sampling_caveat": SINGLE_CAPTURE_SAMPLING_CAVEAT,
            "long_history_status": "NOT_TESTED", "contexts": results,
            "raw_logits_recomputed": False, "camera_dispatch_allowed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--check-only", action="store_true", help="allow structurally valid pending/failed evidence")
    args = parser.parse_args(argv)
    try:
        result = validate(args.manifest, args.check_only)
    except (KeyboardInterrupt, SystemExit):
        # Operator/interpreter shutdown is not an evidence verdict; never swallow it.
        raise
    except Exception as error:  # noqa: BLE001 - the REJECTED envelope must outlive any failure
        # Every other failure -- including RecursionError and OverflowError from a
        # hostile manifest -- must still honour the one-line REJECTED JSON contract.
        print(json.dumps({"status": "REJECTED", "qualified": False, "error": str(error)}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
