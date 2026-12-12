from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENTAL = PROJECT / "experimental"
if str(EXPERIMENTAL) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTAL))

_LOCAL_LEAK = re.compile(r"/(?:Users|Volumes|home|root)/|(?<![A-Za-z0-9_.])(?:\d{1,3}\.){3}\d{1,3}")


def test_camera_agent_paged_manifest_checksums_and_hygiene() -> None:
    rel_dir = PROJECT / "release" / "camera-agent-paged"
    manifest = json.loads((rel_dir / "camera-agent-paged-manifest.v1.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "pico.minicpm5.camera-agent-paged-manifest.v1"
    assert manifest["release_tag"] == "camera-agent-paged-20261212-r3"
    assert manifest["supersedes_release_tag"] == "camera-agent-paged-20261212-r2"
    assert manifest["safety_scope"]["camera_dispatch_allowed"] is False
    assert manifest["model_provenance"]["raw_checkpoint_included"] is False
    assert manifest["model_provenance"]["sdk_libraries_included"] is False
    assert manifest["model_provenance"]["zero_leakage_six_gram_overlaps"] == 0
    assert manifest["model_provenance"]["eagle_zero_leakage_six_gram_overlaps"] == 0
    assert manifest["model_provenance"]["eagle_banned_camera_terms_hits"] == 0
    assert manifest["model_provenance"]["eagle_draft_vocab_size"] == 30720

    s8 = manifest["real_board_results"]["native_s8"]
    assert s8["forced_top1"] == 364
    assert s8["forced_total"] == 365
    assert s8["forced_top1"] >= manifest["real_board_results"]["gate_v3_threshold"]
    assert s8["free_off_exact_cases"] == 10
    assert s8["min_cos"] > 0.99
    assert s8["mmz_delta_mb"] == 0.0

    rec_tag = manifest["real_board_results"]["eagle_npu_recommended_config"]
    eg = manifest["real_board_results"]["eagle_npu_camera11"][rec_tag]
    assert eg["macro_decode_tps"] >= 23.0
    assert eg["semantic_tool_and_params_exact_cases"] == 10
    assert eg["tool_name_exact_cases"] == 11
    assert eg["mmz_delta_mb"] == 0.0
    assert eg["warm_prefix"]["mean_warm_ttft_ms"] < 550.0

    mt = manifest["real_board_results"]["eagle_npu_1k_to_4k_multiturn_16k_pool"]
    assert mt["max_pool_pages"] == 16
    assert mt["mmz_delta_mb"] == 0.0
    assert len(mt["eagle_only_d3_turns"]) == 5
    assert all(t["eagle_synced"] is True and t["pld_steps"] == 0 for t in mt["eagle_only_d3_turns"])

    r3 = manifest["real_board_results"]["r3_runtime_and_tile15_optimization"]
    assert r3["decode_s8_om"] is None
    assert r3["verify_tile15_anchor"] is True
    assert r3["mmz_delta_mb"] == 0.0
    assert r3["warm_810tok_ttft_ms"] < 200.0
    assert r3["camera11_t2_xtight_w2"]["macro_decode_tps"] >= 25.0
    assert r3["camera11_t2_xtight_w2"]["semantic_tool_and_params_exact_cases"] == 10
    assert r3["camera11_t2_xtight_w2"]["tool_name_exact_cases"] == 11
    assert r3["camera11_d4_max_exact"]["free_exact_cases"] == 10
    p16 = r3["plan_a_16k_dynamic_lifecycle"]
    assert p16["max_active_pages"] == 16 and p16["sink_pages"] == 1 and p16["mmz_delta_mb"] == 0.0
    assert any(m["stage"] == "17K_evict" and m["evicted"] == 1 and m["sink_pinned"] and m["synced"] for m in p16["milestones"])

    sums_lines = [
        line.strip().split()
        for line in (rel_dir / "SHA256SUMS.camera-agent-paged").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sums_map = {name: digest for digest, name in sums_lines}
    assert len(sums_map) == len(manifest["assets"]) == 16
    for asset in manifest["assets"]:
        assert sums_map[asset["name"]] == asset["sha256"]
        assert asset["bytes"] > 0

    for ev in manifest["evidence_files"]:
        ev_path = rel_dir / ev
        assert ev_path.is_file(), f"Missing evidence file: {ev}"
        parsed = json.loads(ev_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and parsed

    # Zero private path or LAN IP leaks across release records, docs, and compiler scripts
    check_paths = list(rel_dir.iterdir()) + [
        PROJECT / "docs" / "CAMERA_AGENT_ZERO_ATC_QAT.md",
        PROJECT / "docs" / "CAMERA_AGENT_ZERO_ATC_QAT.zh-CN.md",
        EXPERIMENTAL / "zero_atc_compiler" / "repack_litelm_m.py",
        EXPERIMENTAL / "zero_atc_compiler" / "score_board_logits.py",
    ]
    for p in check_paths:
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            assert _LOCAL_LEAK.search(text) is None, f"local path/IP leak in {p}"


def test_score_s16_dump_and_repack_helpers(tmp_path: Path) -> None:
    from zero_atc_compiler import repack_litelm_m as R
    from zero_atc_compiler.score_board_logits import score_s16_dump

    # 1) FP16 clamp u16 round-trip
    assert R.u16_f16(R.FP16_CLAMP_HI_U16) == 65504.0
    assert R.u16_f16(R.S16_CLAMP_HI_U16) == 16384.0
    assert R.u16_f16(R.ATTN_CLAMP_HI_U16) == 4096.0
    assert R.f16_u16(1.0 / 256.0) == 0x1C00

    # 2) FP16-aware symmetric W8 quantization accuracy check
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.05, size=(64, 32)).astype(np.float64)
    w_i8, req_f16, cos = R.quantize_fp16_aware(w, ratio=10.0)
    assert w_i8.dtype == np.int8 and w_i8.shape == (64, 32)
    assert req_f16.dtype == np.float16 and np.all(req_f16 > 0)
    assert cos > 0.9998

    # 3) Full-vocab S16 logit scorer round-trip
    ref = rng.normal(0.0, 5.0, size=(4, 128)).astype(np.float16)
    ref[0, 17] = np.float16(15.0)
    ref_path = tmp_path / "ref.npy"
    np.save(str(ref_path), ref)
    s16 = np.clip(np.round(ref.astype(np.float32) * 256.0), -32768, 32767).astype("<i2")
    s16_path = tmp_path / "pred.bin"
    s16.tofile(str(s16_path))

    report = score_s16_dump(s16_path, ref_path)
    assert report["n_tokens"] == 4
    assert report["top1_agree_vs_fp32_logits"] == 4
    assert report["min_cos"] > 0.99999
    assert report["mismatches"] == []
