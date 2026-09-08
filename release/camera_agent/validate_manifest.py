#!/usr/bin/env python3
"""Validate portable camera evidence; default refuses an unqualified release.

This is a manifest/evidence gate, not a model runner or raw-logit recomputation.
Completed comparisons require a separately hash-bound consensus audit receipt.

Release gate v2.1: for every context configuration the evidence is a K=3
consensus of three independent full captures. At each of the 365 golden
generation steps (EOS decisions included) the device's forced-prefix top-1
decision is the per-step mode of the three captures when at least two agree,
otherwise null; the configuration qualifies when at least 362 consensus
decisions equal the original HF CPU FP32 golden greedy token. A null (unstable)
step counts as a disagreement. Cosines and free-text exactness are validated
structurally and reported; they never decide qualification. v1 and v2
(single-capture) evidence have no upgrade path and are refused.

All three captures must come from the one pinned target board (TARGET_BOARD)
and from three distinct board capture SESSIONS (see `capture_sessions`);
cross-board evidence and three re-derivations of one capture are refused here
rather than only in the payload preparer, because this file is what a third
party runs on the published payload. Session identity never asks the device
outputs to differ: a byte-repeatable board is allowed to emit identical logits
in all three captures.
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
SCHEMA = "camera-agent-release.v2.1"
COMPARISON_SCHEMA = "camera-agent-context-comparison.v2.1"
AUDIT_SCHEMA = "camera-agent-context-audit.v2.1"
AUDIT_STATUS = "PASS_CONSENSUS_OF_3_INDEPENDENT_AUDITS"
CONTEXTS = (8192, 10240, 16384)
VOCABULARY = 130560
EOS_TOKENS = (1, 130073)
FORCED_STEPS = 365
TOP1_THRESHOLD = 362
CONSENSUS_K = 3
CONSENSUS_RULE = ("per-step mode of K independent captures; a step without a 2-of-K majority is null "
                  "and counts as a disagreement")
# The one board the release is qualified on. Boot ids differ between captures
# (the board reboots on its own) and are recorded, never pinned; this stable
# identity is pinned. The Euler SS928 demo board is a cross-board reference and
# can never stand in for it.
TARGET_BOARD = {
    "machine_id": "a3855d88c48740f78f64d2e8817c1a5c",
    "hostname": "orangepiaifly",
    "device_tree_model": "Orange Pi Ai Fly eMMC",
}
# One board capture session per capture. Only SESSION_BINDING_FIELDS have to
# be pairwise distinct; the boot id and the per-context bench lease tag are
# recorded and may repeat across the three captures.
SESSION_KEYS = "board_report_sha256 board_output_root_sha256 bench_lock_tag boot_id"
SESSION_BINDING_FIELDS = ("board_output_root_sha256", "board_report_sha256")
DUPLICATE_SESSION_REFUSAL = (
    "the three captures are not three distinct board capture sessions: two of them share one board-side report.json "
    "or one board-side capture output root, so the evidence is three derivations of ONE capture; a single capture has "
    "no upgrade path and three independent captures are required")
CROSS_BOARD_REFUSAL = (
    "capture board is not the pinned target board "
    f"({TARGET_BOARD['machine_id']} / {TARGET_BOARD['hostname']} / {TARGET_BOARD['device_tree_model']}): "
    "cross-board evidence, including the Euler SS928 demo board, is reference only and is refused")
GATE = {
    "id": "forced_top1_agreement.v2.1",
    "criterion": "forced_top1_agreement_count",
    "operator": ">=",
    "threshold": TOP1_THRESHOLD,
    "of": FORCED_STEPS,
    "reference": "original_hf_cpu_fp32_golden_greedy_token",
    "numeric_mode": "forced",
    "include_eos_decision": True,
    "same_full_input_prefix_required": True,
    "consensus": {"k": CONSENSUS_K, "rule": CONSENSUS_RULE},
    "report_only": ["forced_cosines", "free_aligned_cosines", "free_text_exact",
                    "free_token_ids_exact", "free_eos_exact", "free_finish_reason_exact",
                    "free_outputs_per_capture", "per_capture_counts"],
}
REFUSED_COMPARISONS = {
    "camera-agent-context-comparison.v1": "v1 comparison evidence is refused: it carries no per-step device top-1 "
                                          "decisions and has no upgrade path; re-audit the raw capture with the v2 auditor",
    "camera-agent-context-comparison.v2": "v2 single-capture comparison is refused for v2.1 (needs a K=3 consensus "
                                          "projection); a single capture has no upgrade path",
}
REFUSED_RECEIPTS = {
    "camera-agent-context-audit.v1": "v1 audit receipt is refused: a v2.1 comparison needs a v2.1 consensus receipt",
    "camera-agent-context-audit.v2": "v2 single-capture audit receipt is refused for v2.1: a K=3 consensus receipt "
                                     "binding the three source receipts is required",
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


def consensus_ids(values, label):
    """Consensus decisions: one token per golden step, or null where the captures had no 2-of-3 majority."""
    require(isinstance(values, list) and values and len(values) <= 128
            and all(t is None or (type(t) is int and 0 <= t < VOCABULARY) for t in values), f"invalid {label}")
    return values


def sha_list(values, label, distinct):
    require(isinstance(values, list) and len(values) == CONSENSUS_K
            and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in values)
            and (not distinct or len(set(values)) == CONSENSUS_K), f"{label}: {CONSENSUS_K} source SHA-256 values required")
    return values


def consensus_feasible(counts, count, steps):
    """Can `count` consensus agreements co-exist with these per-capture agreement counts?

    Derivation for K=3 over `steps` golden decisions. Write p_i for capture i's
    own agreement count, S = p_1 + p_2 + p_3, and C for the consensus count.
    A step is counted for C exactly when at least two captures chose the golden
    token: two agreeing captures already are the mode, and with one or zero
    golden choices the mode is a non-golden token or null. So, sorting the
    counts as a <= b <= c:

      (1) 2*C <= S            a counted step spends at least two capture hits.
      (2) C <= S - c          a counted step hits in every pair of captures (a
                              step missing both of two captures has at most one
                              hit), so C <= p_i + p_j for all pairs; the pair
                              that omits the largest count binds.
      (3) S <= 2*C + steps    a counted step spends at most three hits and any
                              other step at most one: S <= 3C + (steps - C).
      (4) C >= b + c - steps  the two largest capture-hit sets live in `steps`
                              slots, so they overlap on at least b + c - steps
                              of them, and every such overlap is a counted step.
      (5) 0 <= C <= steps.

    C <= max(p_i) is NOT implied and is not enforced: three steps whose lone
    dissenter rotates give p = (2, 2, 2) with C = 3. Conversely C >= min(p_i) is
    false as well. tests/test_camera_release_manifest.py brute-forces every K=3
    hit pattern for small `steps` and proves this predicate accepts exactly the
    realizable (p_1, p_2, p_3, C) tuples -- no false accept, no false reject.
    """
    low, mid, high = sorted(counts)
    total = low + mid + high
    return (0 <= count <= steps and 2 * count <= total and count <= total - high
            and total <= 2 * count + steps and count >= mid + high - steps)


def free_output(output, golden, label):
    keys(output, "generated_text generated_ids finish_reason eos_token_id", label)
    ids = token_ids(output["generated_ids"], f"{label} generated tokens")
    require(isinstance(output["generated_text"], str) and output["finish_reason"] in ("stop", "length"),
            f"invalid free output ({label})")
    eos = ids[-1] if ids[-1] in EOS_TOKENS else None
    require(not any(t in EOS_TOKENS for t in ids[:-1])
            and output["eos_token_id"] == eos
            and (output["finish_reason"] == "stop") == (eos is not None), f"EOS evidence mismatch ({label})")
    return {
        "free_text_exact": output["generated_text"] == golden["generated_text"],
        "free_token_ids_exact": ids == golden["generated_ids"],
        "free_eos_exact": eos == golden["eos"]["token_id"],
        "free_finish_reason_exact": output["finish_reason"] == golden["finish_reason"],
    }


def compare_case(case, golden, unstable_steps):
    """Count consensus forced top-1 agreements against the golden; everything else is report.

    `unstable_steps` is this case's entry of the comparison's
    `consensus.per_case_unstable_steps`; it must equal the number of null
    consensus decisions in the case (each null counts as a disagreement).
    """
    keys(case, "sequence input_ids_sha256 generated_text generated_ids finish_reason eos_token_id "
               "forced_device_top1_token_ids forced_cosines free_aligned_cosines free_outputs_per_capture",
         "comparison case")
    require(type(case["sequence"]) is int and case["sequence"] == golden["sequence"]
            and case["input_ids_sha256"] == ids_sha(golden["input_ids"]), "wrong complete input prefix")
    lead = {key: case[key] for key in ("generated_text", "generated_ids", "finish_reason", "eos_token_id")}
    report = free_output(lead, golden, "capture 1 free output")
    ids, reference = lead["generated_ids"], golden["generated_ids"]
    # Free outputs of every capture are report-only; the v2 free fields carry capture 1.
    per_capture = case["free_outputs_per_capture"]
    require(isinstance(per_capture, list) and len(per_capture) == CONSENSUS_K and per_capture[0] == lead,
            "free outputs per capture drift (capture 1 must lead)")
    captures = [free_output(output, golden, f"capture {index} free output")
                for index, output in enumerate(per_capture, 1)]
    # One consensus decision per golden generation step, including the EOS
    # decision; every capture chose under the golden's own full input prefix.
    top1 = consensus_ids(case["forced_device_top1_token_ids"], "forced device top-1 tokens")
    require(len(top1) == len(reference), "forced device top-1 decision count drift")
    nulls = sum(t is None for t in top1)
    require(type(unstable_steps) is int and unstable_steps == nulls,
            "consensus unstable-step count differs from the case's null decisions")
    common = 0
    for actual, expected in zip(ids, reference):
        if actual != expected:
            break
        common += 1
    aligned = min(len(ids), len(reference), common + 1)
    forced = cosine_values(case["forced_cosines"], len(reference))
    free = cosine_values(case["free_aligned_cosines"], aligned)
    return {
        "forced_top1_agreement_count": sum(a is not None and a == b for a, b in zip(top1, reference)),
        "forced_steps": len(reference),
        "unstable_steps": nulls,
        "report": {
            "minimum_logit_cosine": min(forced + free),
            **report,
            "free_exact_per_capture": [all(flags.values()) for flags in captures],
        },
    }


def capture_sessions(consensus):
    """The three chains must come from three distinct board CAPTURE SESSIONS.

    Distinct source SHAs cannot show this: every file derived from a capture
    (raw comparison, raw audit, portable comparison, receipt) embeds absolute
    local paths, so re-running the pinned comparator and auditor over three
    copies of ONE capture yields three distinct derived SHAs. Each session is
    identified by two board-side facts that are always distinct between two
    genuine sessions and never distinct within one: the digest of that
    session's own board-side report.json, and the digest of the board-side
    capture output root it wrote into (a fresh directory per session, holding
    that session's raw logits).

    The DEVICE OUTPUT is deliberately not part of this test. A byte-repeatable
    board may emit identical logits and identical per-step decisions in all
    three genuine sessions and still qualify; only the session identity has to
    differ. Boot ids (the board reboots on its own) and the per-context bench
    lease tag are recorded and may repeat.
    """
    sessions = consensus["capture_sessions"]
    require(isinstance(sessions, list) and len(sessions) == CONSENSUS_K,
            f"{CONSENSUS_K} capture-session records are required")
    for session in sessions:
        keys(session, SESSION_KEYS, "capture session")
        require(all(isinstance(session[field], str) and re.fullmatch("[a-f0-9]{64}", session[field])
                    for field in SESSION_BINDING_FIELDS)
                and isinstance(session["boot_id"], str) and session["boot_id"]
                and (session["bench_lock_tag"] is None
                     or (isinstance(session["bench_lock_tag"], str) and session["bench_lock_tag"])),
                "capture session identity")
    require([session["boot_id"] for session in sessions] == consensus["capture_boot_ids"],
            "capture session boot ids differ from the recorded capture boot ids")
    for field in SESSION_BINDING_FIELDS:
        require(len({session[field] for session in sessions}) == CONSENSUS_K, DUPLICATE_SESSION_REFUSAL)
    return sessions


def consensus_block(report):
    consensus = report["consensus"]
    keys(consensus, "k rule source_portable_sha256s source_receipt_sha256s source_audit_sha256s per_capture_counts "
                    "min_count max_count consensus_count unstable_steps_total per_case_unstable_steps capture_board "
                    "capture_boot_ids capture_sessions", "consensus")
    require(consensus["k"] == CONSENSUS_K and consensus["rule"] == CONSENSUS_RULE,
            f"consensus K/rule drift: exactly {CONSENSUS_K} independent captures under the v2.1 rule are required")
    sha_list(consensus["source_portable_sha256s"], "source portable comparisons", distinct=False)
    sha_list(consensus["source_receipt_sha256s"], "source receipts", distinct=False)
    sha_list(consensus["source_audit_sha256s"], "source raw audits", distinct=True)
    counts = consensus["per_capture_counts"]
    require(isinstance(counts, list) and len(counts) == consensus["k"] == CONSENSUS_K
            and all(type(c) is int and 0 <= c <= FORCED_STEPS for c in counts)
            and consensus["min_count"] == min(counts) and consensus["max_count"] == max(counts),
            "per-capture counts/min/max drift")
    unstable = consensus["per_case_unstable_steps"]
    require(isinstance(unstable, list) and len(unstable) == 11 and all(type(u) is int and u >= 0 for u in unstable)
            and type(consensus["unstable_steps_total"]) is int and consensus["unstable_steps_total"] == sum(unstable),
            "unstable-step roster drift")
    require(type(consensus["consensus_count"]) is int and 0 <= consensus["consensus_count"] <= FORCED_STEPS,
            "consensus count type")
    # Report-only counts still have to be arithmetic: a consensus count no 2-of-3
    # mode could have produced from these per-capture counts is a fabricated block.
    require(consensus_feasible(counts, consensus["consensus_count"], FORCED_STEPS),
            "per-capture counts cannot produce this consensus count under the 2-of-3 mode")
    board = consensus["capture_board"]
    keys(board, "machine_id hostname device_tree_model", "capture board")
    require(all(isinstance(v, str) and v for v in board.values())
            and isinstance(consensus["capture_boot_ids"], list) and len(consensus["capture_boot_ids"]) == CONSENSUS_K
            and all(isinstance(b, str) and b for b in consensus["capture_boot_ids"]), "capture board/boot identity")
    # Boot ids differ per capture and are recorded, never pinned; the board is pinned.
    require(board == TARGET_BOARD, CROSS_BOARD_REFUSAL)
    capture_sessions(consensus)
    return consensus


def completed_evidence(root, context, golden, ledger):
    evidence = context["test_evidence"]
    keys(evidence, "comparison independent_audit", "test evidence")
    report = read_json(bound(root, evidence["comparison"], ledger))
    audit = read_json(bound(root, evidence["independent_audit"], ledger))
    require(isinstance(report, dict), "comparison is not an object")
    for schema, message in REFUSED_COMPARISONS.items():
        require(report.get("schema") != schema, message)
    keys(report, "schema completed context_tokens checkpoint_sha256 golden_sha256 decode_sha256 reference_scope "
                 "input_contract_sha256 cases consensus", "comparison")
    require(report["schema"] == COMPARISON_SCHEMA and report["completed"] is True, "incomplete comparison")
    require(report["context_tokens"] == context["context_tokens"]
            and report["checkpoint_sha256"] == CHECKPOINT_SHA
            and report["golden_sha256"] == GOLDEN_SHA
            and report["decode_sha256"] == context["camera_om"]["file"]["sha256"]
            and report["reference_scope"] == SCOPE
            and report["input_contract_sha256"] == digest(json.dumps(golden["input_contract"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()),
            "comparison identity/reference contract mismatch")
    consensus = consensus_block(report)
    require(isinstance(audit, dict), "audit receipt is not an object")
    for schema, message in REFUSED_RECEIPTS.items():
        require(audit.get("schema") != schema, message)
    # The receipt names the three captures it certifies -- their portable
    # comparison SHAs, their receipt SHAs and their capture sessions -- not only
    # the consensus file. It is still derived from that same file, so a
    # payload-only check cannot catch a consensus and receipt edited together;
    # catching that needs the three source chains this binding identifies.
    keys(audit, "schema status comparison_sha256 source_portable_sha256s source_receipt_sha256s capture_sessions",
         "consensus audit receipt")
    require(audit == {"schema": AUDIT_SCHEMA, "status": AUDIT_STATUS,
                      "comparison_sha256": evidence["comparison"]["sha256"],
                      "source_portable_sha256s": consensus["source_portable_sha256s"],
                      "source_receipt_sha256s": consensus["source_receipt_sha256s"],
                      "capture_sessions": consensus["capture_sessions"]}, "consensus audit binding failed")
    require(isinstance(report["cases"], list) and len(report["cases"]) == 11, "need all 11 cases")
    rows = [compare_case(a, b, u) for a, b, u in zip(report["cases"], golden["cases"], consensus["per_case_unstable_steps"])]
    require(sum(row["forced_steps"] for row in rows) == FORCED_STEPS, "forced decision roster is not 365 steps")
    count = sum(row["forced_top1_agreement_count"] for row in rows)
    require(consensus["consensus_count"] == count, "consensus count claim differs from the recount")
    summary = {"consensus_k": CONSENSUS_K, "per_capture_counts": list(consensus["per_capture_counts"]),
               "min_count": consensus["min_count"], "max_count": consensus["max_count"],
               "unstable_steps_total": consensus["unstable_steps_total"]}
    return count >= TOP1_THRESHOLD, count, rows, summary


def validate(path, check_only=False):
    path = Path(path).resolve(strict=True)
    root, ledger = path.parent, {}
    payload = path.read_bytes()
    manifest = read_json(payload)
    keys(manifest, "schema release checkpoint_sha256 qualification_scope qualified long_history_status golden gate contexts", "manifest")
    require(manifest["schema"] != "camera-agent-release.v1", "v1 release manifest is refused; no upgrade path")
    require(manifest["schema"] != "camera-agent-release.v2",
            "v2 single-capture release manifest is refused for v2.1 (needs K=3 consensus evidence); no upgrade path")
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
                      "forced_top1_agreement_count forced_top1_threshold consensus_k per_capture_counts", "context")
        require(context["forced_top1_threshold"] == TOP1_THRESHOLD, "per-context threshold drift")
        require(context["consensus_k"] == CONSENSUS_K, "per-context consensus K drift")
        passed, count, rows, summary = False, None, [], None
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
                passed, count, rows, summary = completed_evidence(root, context, golden, ledger)
        claimed = context["forced_top1_agreement_count"]
        require(type(claimed) is type(count) and claimed == count, "unsupported forced top-1 agreement claim")
        captures = None if summary is None else summary["per_capture_counts"]
        require(context["per_capture_counts"] == captures, "unsupported per-capture count claim")
        require(type(context["qualified"]) is bool and context["qualified"] == passed, "unsupported context qualification")
        results.append({"context_tokens": context["context_tokens"], "qualified": passed,
                        "forced_top1_agreement_count": count, "forced_top1_threshold": TOP1_THRESHOLD,
                        "consensus_k": CONSENSUS_K, "per_capture_counts": captures,
                        "min_count": None if summary is None else summary["min_count"],
                        "max_count": None if summary is None else summary["max_count"],
                        "unstable_steps_total": None if summary is None else summary["unstable_steps_total"],
                        "cases": rows})
    qualified = all(row["qualified"] for row in results)
    require(type(manifest["qualified"]) is bool and manifest["qualified"] == qualified, "unsupported release qualification")
    for artifact, record in list(ledger.items()):
        require(file_hash(artifact) == (record["bytes"], record["sha256"]), "bound artifact changed during validation")
    require(path.read_bytes() == payload, "manifest changed during validation")
    require(check_only or qualified, "NOT_QUALIFIED: camera OM or completed passing evidence missing")
    return {"status": "QUALIFIED_SHORT_PROMPT_CAMERA11_FORCED_TOP1_V2_1_CONSENSUS3" if qualified else "VALID_UNQUALIFIED_MANIFEST",
            "qualified": qualified, "gate": GATE["id"], "forced_top1_threshold": TOP1_THRESHOLD,
            "consensus_k": CONSENSUS_K, "long_history_status": "NOT_TESTED", "contexts": results,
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
