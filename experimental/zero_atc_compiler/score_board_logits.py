#!/usr/bin/env python3
"""Exact full-vocabulary (130,560-vocab) cosine & top-2 margin scorer for real-board S16 logit dumps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def score_s16_dump(s16_bin: Path, ref_f16_npy: Path, scale: float = 1.0 / 256.0) -> dict:
    ref = np.load(str(ref_f16_npy)).astype(np.float32)
    raw = np.fromfile(str(s16_bin), dtype="<i2")
    assert raw.size == ref.size, f"Size mismatch: {raw.size} vs {ref.size}"
    pred = raw.reshape(ref.shape).astype(np.float32) * scale

    num = np.sum(pred * ref, axis=1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12
    cos = num / den

    pred_top1 = np.argmax(pred, axis=1)
    ref_top1 = np.argmax(ref, axis=1)
    agree = int(np.sum(pred_top1 == ref_top1))

    ref_part = np.partition(ref, -2, axis=1)
    ref_margin = ref_part[:, -1] - ref_part[:, -2]
    mism_idx = np.where(pred_top1 != ref_top1)[0].tolist()
    mism_details = [
        {
            "global_tok": int(i),
            "pred": int(pred_top1[i]),
            "ref": int(ref_top1[i]),
            "cos": round(float(cos[i]), 6),
            "ref_margin": round(float(ref_margin[i]), 4),
            "pred_logit_diff": round(float(pred[i, pred_top1[i]] - pred[i, ref_top1[i]]), 4),
        }
        for i in mism_idx
    ]
    return {
        "n_tokens": int(ref.shape[0]),
        "top1_agree_vs_fp32_logits": agree,
        "min_cos": round(float(np.min(cos)), 6),
        "p01_cos": round(float(np.percentile(cos, 1)), 6),
        "p05_cos": round(float(np.percentile(cos, 5)), 6),
        "p50_cos": round(float(np.percentile(cos, 50)), 6),
        "mean_cos": round(float(np.mean(cos)), 6),
        "max_abs_diff_p95": round(float(np.percentile(np.max(np.abs(pred - ref), axis=1), 95)), 4),
        "mismatches": mism_details,
    }


def main():
    ap = argparse.ArgumentParser(description="Score real-board 1/256 S16 logit dumps against FP32 reference.")
    ap.add_argument("s16_bin", type=Path, help="Raw little-endian int16 logits dump")
    ap.add_argument("--ref", type=Path, required=True, help="FP16 numpy reference logits (.npy)")
    ap.add_argument("--scale", type=float, default=1.0 / 256.0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = score_s16_dump(args.s16_bin, args.ref, scale=args.scale)
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
