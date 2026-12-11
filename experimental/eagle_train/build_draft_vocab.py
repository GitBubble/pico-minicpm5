#!/usr/bin/env python3
"""Build hardware-exact V_draft = 30,720 Draft Vocabulary for MiniCPM5-1B (Zero Leakage!).

30,720 = 192 * 160 (CHUNK_W) = 120 * 256 (transpose tile) = 30 * 1024 (block-max)
Shrinks SS928V100 W4-PLUT Draft Head from 97.6 MiB (9.6 ms) -> 22.97 MiB (~2.2 ms NPU).

Method (100% Zero Leakage — strictly training split + filtered corpora + tokenizer specials):
  1. Compute MiniCPM5-1B's exact expected softmax distribution E[P_MiniCPM5(v)] over all
     130,560 tokens on the strictly TRAIN split (~seq_is_val) of train_onpol & train_tf H.
     (Eliminates singleton/hapax noise and captures ALL assistant EN/ZH/Code/Math alternatives!)
  2. Blend with broad filtered corpus token frequencies (C4 EN, Simplified WikiZH, CPython stdlib)
     and mandatory tokenizer specials / bytes / ASCII / digits / Markdown / LaTeX / CJK punct.
  3. Evaluate exact coverage of 15,360 vs 20,480 vs 30,720 on BOTH:
       (a) Strictly unseen val_onpol & val_tf sequences
       (b) MiniCPM5-1B's greedy generations on ALL 11 strictly held-out prompts
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eagle_model import rms_norm_w

MODEL_DIR = Path(os.environ.get("MINICPM5_MODEL_DIR", "model/minicpm5-1b"))
CORPUS_DIR = Path(os.environ.get("PICO_CALIB_CORPUS_DIR", "work/calib_corpus"))
_WORK_DIR = Path(os.environ.get("PICO_EAGLE_WORK_DIR", "work/eagle"))
DATASET_PATH = _WORK_DIR / "data" / "eagle_dataset.pt"
HELDOUT_CACHE = _WORK_DIR / "heldout_rollouts_cache.pt"
OUT_NPY = _WORK_DIR / "draft_vocab_ids_30720.npy"
OUT_REPORT = _WORK_DIR / "draft_vocab_coverage.json"

EXCLUDE_KEYWORDS = [
    "tcp congestion",
    "embedded linux",
    "symmetric and asymmetric",
    "encryption",
    "天空是蓝",
    "天空是藍",
    "日落",
    "关系型数据库",
    "非关系型数据库",
    "进程和线程",
    "多线程",
    "lru cache",
    "lru_cache",
    "doubly linked",
    "快速排序",
    "归并排序",
    "quicksort",
    "mergesort",
    "train leaves city",
    "进水管",
    "出水管",
    "transformer attention",
    "kv cach",
    "capital of france",
    "photosynthe",
    "光合作用",
    "神经网络",
    "神經網絡",
    "长城",
    "長城",
    "celsius",
    "fahrenheit",
    "palindrome",
    "zephyr",
    "orion",
    "cobalt",
    "ember",
    "quartz-8419",
    "def add(",
    "1, 2, 3, 4",
]

TRAD_CHARS = set("爲臺臺灣歷國際體機電網絡軟件數據庫進程線程架構內存磁盤文檔這說們與為發經動會時國學點對實過還進樣麼開問題長書寫號從無義讓給種關條線類變邊處圖觀響設達應標運計構檢調優該壓縮載轉")
SIMP_CHARS = set("为台台湾历国际体机电网络软件数据库进程线程架构内存磁盘文档这说们与发经动会时国学点对实过还进样么开问题长书写号从无义让给种关条线类变边处图观响设达应标运计构检调优该压缩载转")


def is_excluded(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in EXCLUDE_KEYWORDS)


def is_simplified_zh(text: str) -> bool:
    sample = text[:800]
    sc = sum(1 for c in sample if c in SIMP_CHARS)
    tc = sum(1 for c in sample if c in TRAD_CHARS)
    return sc >= 4 and sc >= 5 * tc


def collect_mandatory_tokens(tok: Tokenizer, model_dir: Path) -> set[int]:
    mandatory: set[int] = set()
    tc = json.loads((model_dir / "tokenizer_config.json").read_text())
    added = tc.get("added_tokens_decoder", {})
    for tid_str, meta in added.items():
        content = meta.get("content", "")
        if not content.startswith("<unused_token_"):
            mandatory.add(int(tid_str))

    V = tok.get_vocab_size()
    for tid in range(min(300, V)):
        t = tok.id_to_token(tid)
        if t is not None and not t.startswith("<unused_token_"):
            mandatory.add(tid)

    for ch_ord in range(128):
        for tid in tok.encode(chr(ch_ord), add_special_tokens=False).ids:
            mandatory.add(tid)

    for n in range(1000):
        for tid in tok.encode(str(n), add_special_tokens=False).ids:
            mandatory.add(tid)

    primitives = [
        "\n", "\n\n", "  ", "    ", "        ", "\t", "```", "```python", "```cpp", "```c",
        "```js", "```sql", "```bash", "**", "**:", "**：", "**\n", ":**", ":**\n", "** ",
        "###", "##", "####", "### ", "## ", "- ", "* ", "1. ", "2. ", "3. ", "4. ", "5. ",
        "$$", " $$\n", "\\(", "\\)", "\\[", "\\]", "\\frac", "\\times", "\\div", "\\approx",
        "==", "!=", "<=", ">=", "->", "=>", "+=", "-=", "*=", "/=", "//", "::", "&&", "||",
        "def ", "class ", "return ", "import ", "from ", "if ", "else:", "elif ", "for ",
        "while ", "True", "False", "None", "self.", "len(", "range(", "print(", "int", "str",
        "float", "list", "dict", "set", "tuple", "O(1)", "O(n)", "O(log n)", "O(n log n)",
        "：", "，", "。", "、", "；", "？", "！", "（", "）", "“", "”", "《", "》", "—", "…",
    ]
    for s in primitives:
        for tid in tok.encode(s, add_special_tokens=False).ids:
            mandatory.add(tid)

    for tid in range(V):
        s = tok.decode([tid], skip_special_tokens=True)
        if s and ("**" in s or "```" in s or "$$" in s or "###" in s) and len(s) <= 8:
            mandatory.add(tid)

    return mandatory


def count_tokens_in_texts(tok: Tokenizer, texts: list[str], vocab_size: int) -> np.ndarray:
    counts = np.zeros(vocab_size, dtype=np.int64)
    batch_sz = 256
    for i in range(0, len(texts), batch_sz):
        encs = tok.encode_batch(texts[i : i + batch_sz], add_special_tokens=False)
        for e in encs:
            ids = np.asarray(e.ids, dtype=np.int64)
            if ids.size > 0:
                np.add.at(counts, ids, 1)
    return counts


@torch.inference_mode()
def expected_teacher_probs(
    H_flat: torch.Tensor,
    indices: np.ndarray,
    final_norm_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    acc = torch.zeros(lm_head_w.shape[0], dtype=torch.float32, device=device)
    for i in range(0, len(indices), batch_size):
        h = H_flat[indices[i : i + batch_size]].to(device=device, dtype=torch.float32)
        u = rms_norm_w(h, final_norm_w, 1e-6)
        logits = F.linear(u.to(lm_head_w.dtype), lm_head_w).float()
        acc += F.softmax(logits, dim=-1).sum(dim=0)
    return (acc / max(float(len(indices)), 1.0)).cpu().numpy().astype(np.float64)


def evaluate_coverage(
    vocab_arr: np.ndarray,
    rollouts: list[dict],
    val_onpol_tokens: np.ndarray,
    val_tf_tokens: np.ndarray,
) -> dict:
    vocab_set = set(vocab_arr.tolist())
    val_onpol_cov = float(np.isin(val_onpol_tokens, vocab_arr).mean())
    val_tf_cov = float(np.isin(val_tf_tokens, vocab_arr).mean())

    per_prompt = []
    cat_hits = {}
    cat_tots = {}
    tot_gen = 0
    hit_gen = 0
    for rec in rollouts:
        p_len = rec["prompt_len"]
        gen_ids = rec["X"][p_len:]
        h = sum(1 for tid in gen_ids if tid in vocab_set)
        n = len(gen_ids)
        tot_gen += n
        hit_gen += h
        cat = rec["category"]
        cat_hits[cat] = cat_hits.get(cat, 0) + h
        cat_tots[cat] = cat_tots.get(cat, 0) + n
        per_prompt.append({
            "name": rec["name"],
            "category": cat,
            "gen_tokens": n,
            "covered": h,
            "coverage": round(h / max(n, 1), 5),
            "missed_tokens": n - h,
        })

    by_cat = {c: round(cat_hits[c] / max(cat_tots[c], 1), 5) for c in cat_tots}
    return {
        "val_onpol_coverage": round(val_onpol_cov, 6),
        "val_onpol_n": int(val_onpol_tokens.size),
        "val_tf_coverage": round(val_tf_cov, 6),
        "val_tf_n": int(val_tf_tokens.size),
        "heldout_11_micro_coverage": round(hit_gen / max(tot_gen, 1), 6),
        "heldout_11_macro_coverage": round(float(np.mean([p["coverage"] for p in per_prompt])), 6),
        "heldout_11_missed_total": tot_gen - hit_gen,
        "heldout_11_total_gen_tokens": tot_gen,
        "heldout_11_by_category": by_cat,
        "heldout_11_per_prompt": per_prompt,
    }


def main():
    t0 = time.time()
    rng = random.Random(20261212)
    device = torch.device("mps")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    V = tok.get_vocab_size()
    assert V == 130560

    mandatory = collect_mandatory_tokens(tok, MODEL_DIR)
    print(f"Mandatory base tokens: {len(mandatory)}", flush=True)

    with safe_open(str(MODEL_DIR / "model-00000-of-00001.safetensors"), framework="pt", device="cpu") as f:
        final_norm_w = f.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32)
        lm_head_w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    # 1. Load strictly TRAIN split hidden states for MiniCPM5 expected soft distribution
    ds = torch.load(str(DATASET_PATH), map_location="cpu", weights_only=False)
    H_flat = ds["H"]
    X_flat = ds["X"].numpy()
    V_flat = ds["VALID"].numpy()
    starts = ds["seq_starts"].numpy()
    lens = ds["seq_lens"].numpy()
    is_onpol = ds["seq_is_onpol"].numpy()
    is_val = ds["seq_is_val"].numpy()

    tr_op_idx, tr_tf_idx, va_op_toks, va_tf_toks = [], [], [], []
    for sid in range(len(lens)):
        st, L = int(starts[sid]), int(lens[sid])
        v_s = V_flat[st : st + L]
        pos_idx = np.nonzero(v_s[:-1])[0] + st
        tgt = X_flat[pos_idx + 1]
        if is_onpol[sid]:
            if is_val[sid]:
                va_op_toks.append(tgt)
            else:
                tr_op_idx.append(pos_idx)
        else:
            if is_val[sid]:
                va_tf_toks.append(tgt)
            else:
                tr_tf_idx.append(pos_idx[::3])

    tr_op_idx = np.concatenate(tr_op_idx)
    tr_tf_idx = np.concatenate(tr_tf_idx)
    va_op_arr = np.concatenate(va_op_toks)
    va_tf_arr = np.concatenate(va_tf_toks)

    print(
        f"Computing MiniCPM5 expected soft probs on TRAIN split "
        f"(train_onpol={len(tr_op_idx):,}, train_tf_sub={len(tr_tf_idx):,})...",
        flush=True,
    )
    p_op_soft = expected_teacher_probs(H_flat, tr_op_idx, final_norm_w, lm_head_w, device)
    p_tf_soft = expected_teacher_probs(H_flat, tr_tf_idx, final_norm_w, lm_head_w, device)

    # 2. Broad corpus frequencies (C4 EN + Simplified WikiZH + CPython stdlib)
    en_docs = []
    with gzip.open(CORPUS_DIR / "c4-validation.00000-of-00008.json.gz", "rt", encoding="utf-8") as f:
        for line in f:
            txt = json.loads(line).get("text", "").strip()
            if len(txt) >= 200 and not is_excluded(txt):
                en_docs.append(txt)
    rng.shuffle(en_docs)

    df = pl.read_parquet(
        CORPUS_DIR / "wikipedia-20231101.zh-train-00002-of-00006.parquet",
        columns=["title", "text"],
    )
    zh_docs = []
    for row in df.iter_rows(named=True):
        full = f"{(row['title'] or '').strip()}\n{(row['text'] or '').strip()}".strip()
        if len(full) >= 200 and not is_excluded(full) and is_simplified_zh(full):
            zh_docs.append(full)
    rng.shuffle(zh_docs)

    py_docs = []
    for p in sorted(Path(sysconfig.get_paths()["stdlib"]).rglob("*.py")):
        if "test" in p.parts or "__pycache__" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) >= 300 and not is_excluded(txt):
            py_docs.append(txt)

    c_en = count_tokens_in_texts(tok, en_docs[:18000], V)
    c_zh = count_tokens_in_texts(tok, zh_docs[:18000], V)
    c_py = count_tokens_in_texts(tok, py_docs, V)
    p_en = c_en.astype(np.float64) / max(float(c_en.sum()), 1.0)
    p_zh = c_zh.astype(np.float64) / max(float(c_zh.sum()), 1.0)
    p_py = c_py.astype(np.float64) / max(float(c_py.sum()), 1.0)

    # Combine MiniCPM5 expected soft probs (0.70) + broad corpus (0.30)
    score = (
        0.55 * p_op_soft
        + 0.15 * p_tf_soft
        + 0.12 * p_en
        + 0.13 * p_zh
        + 0.05 * p_py
    )

    tc = json.loads((MODEL_DIR / "tokenizer_config.json").read_text())
    unused_ids = {
        int(k) for k, v in tc.get("added_tokens_decoder", {}).items()
        if v.get("content", "").startswith("<unused_token_")
    }
    for uid in unused_ids:
        score[uid] = -1.0
    for mid in mandatory:
        if mid not in unused_ids:
            score[mid] += 10.0

    ranked = np.argsort(-score, kind="stable")

    # Read-only coverage measurement on 11 held-out prompts
    rollouts = torch.load(str(HELDOUT_CACHE), map_location="cpu", weights_only=False)

    comparison = {}
    for v_size in (15360, 20480, 30720):
        ids = np.sort(ranked[:v_size].astype(np.int32))
        assert ids.shape == (v_size,) and len(np.unique(ids)) == v_size
        assert v_size % 160 == 0 and v_size % 256 == 0 and v_size % 1024 == 0
        cov = evaluate_coverage(ids, rollouts, va_op_arr, va_tf_arr)
        comparison[str(v_size)] = cov
        print(
            f"\n[V_draft={v_size:,}] val_onpol={cov['val_onpol_coverage']*100:.2f}% | "
            f"val_tf={cov['val_tf_coverage']*100:.2f}% | "
            f"Held-Out 11-Prompt: micro={cov['heldout_11_micro_coverage']*100:.2f}% "
            f"(macro={cov['heldout_11_macro_coverage']*100:.2f}%, "
            f"missed={cov['heldout_11_missed_total']}/{cov['heldout_11_total_gen_tokens']}) | "
            f"by_cat={cov['heldout_11_by_category']}",
            flush=True,
        )
        if v_size == 30720:
            OUT_NPY.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(OUT_NPY), ids)
            for p in cov["heldout_11_per_prompt"]:
                print(
                    f"    {p['name']:14s} ({p['category']:9s}): {p['covered']:3d}/{p['gen_tokens']:3d} "
                    f"= {p['coverage']*100:5.2f}% (missed={p['missed_tokens']})",
                    flush=True,
                )

    report = {
        "vocab_size": 30720,
        "alignment": {
            "div_160_chunk_w": 30720 // 160,
            "div_256_transpose": 30720 // 256,
            "div_1024_blockmax": 30720 // 1024,
        },
        "mixture_weights": {
            "train_onpol_expected_soft_prob": 0.55,
            "train_tf_expected_soft_prob": 0.15,
            "c4_en": 0.12,
            "simp_wikizh": 0.13,
            "stdlib_py": 0.05,
        },
        "mandatory_tokens": len(mandatory),
        "comparison": comparison,
        "wall_sec": round(time.time() - t0, 2),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {OUT_NPY} and {OUT_REPORT} in {report['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
