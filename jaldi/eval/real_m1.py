"""M1 on real speech: late meaning-flip rate per language, with grouped bootstrap CIs and a
language-gap estimate. Also the judge audit (export a sample for hand labels, score it).

Definitions (all from labels.jsonl, no hand-set numbers):
  flip          some partial looked complete (actionable) but the judge says the final transcript conflicts
  late flip@k   a conflicting complete-looking partial exists that is missing only the last <=k words
Gap CI: each language's turns are bootstrapped independently, difference of means, 95% percentile CI.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict

import numpy as np

from ..config import Config
from ..io import read_jsonl
from ..sim import policy as P
from ..sim.simulate import evaluate, has_meaning_flip, make_view, oracle_headroom
from ..text import tokens
from .metrics import mean_ci

LANGS = ("en", "hi", "hinglish")


def late_flip(turn: dict, k: int) -> bool:
    n_final = len(tokens(turn["final_text"]))
    for p in turn["partials"]:
        if p["actionable"] and p["contradicts"]:
            missing = n_final - len(tokens(p["text"]))
            if 1 <= missing <= k:
                return True
    return False


def gap_ci(a: list[float], b: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """mean(a) - mean(b) with independent bootstrap of both samples."""
    if not a or not b:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def real_m1(turns: list[dict], cfg: Config, base_lang: str = "en") -> dict:
    out: dict = {"by_lang": {}, "gap_vs_base": {}, "pause_sweep_test": {}, "base_lang": base_lang,
                 "note": "flip = complete-looking partial whose reply would be wrong given the final transcript"}
    series: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for lang in LANGS:
        ts = [t for t in turns if t["lang"] == lang]
        if not ts:
            continue
        flips = [float(has_meaning_flip(t)) for t in ts]
        l1 = [float(late_flip(t, 1)) for t in ts]
        l2 = [float(late_flip(t, 2)) for t in ts]
        series[lang] = {"flip": flips, "late_flip_1": l1, "late_flip_2": l2}
        rel = [p["relation"] for t in ts for p in t["partials"]]
        out["by_lang"][lang] = {
            "n_turns": len(ts), "n_speakers": len({t["speaker"] for t in ts}),
            "mean_final_words": float(np.mean([len(tokens(t["final_text"])) for t in ts])),
            "mean_wer_vs_reference": float(np.mean([t["wer"] for t in ts])),
            "meaning_flip_rate": mean_ci(flips, cfg.bootstrap, cfg.seed),
            "late_flip_rate_last1_word": mean_ci(l1, cfg.bootstrap, cfg.seed),
            "late_flip_rate_last2_words": mean_ci(l2, cfg.bootstrap, cfg.seed),
            "l2_headroom_ms_median": float(np.median([oracle_headroom(t, "l2") for t in ts])),
            "relation_share": {r: rel.count(r) / len(rel) for r in ("same", "less", "conflict")},
        }
    if base_lang in series:
        for lang in series:
            if lang == base_lang:
                continue
            out["gap_vs_base"][lang] = {
                m: gap_ci(series[lang][m], series[base_lang][m], cfg.bootstrap, cfg.seed)
                for m in ("flip", "late_flip_1", "late_flip_2")}
    test = [t for t in turns if t["split"] == "test"]
    for lang in LANGS:
        views = [make_view(t) for t in test if t["lang"] == lang]
        if not views:
            continue
        out["pause_sweep_test"][lang] = [
            {"x_ms": x, **evaluate(views, [P.pause(v, x) for v in views], "l2", cfg.time_to_ready_ms,
                                   cfg.max_speculations, cfg.endpoint_delay_ms)}
            for x in cfg.pause_sweep_ms]
    return out


def export_audit(labels_path: str, out_csv: str, n_per_lang: int = 60, seed: int = 0) -> int:
    """Stratified sample of judged partials for hand labelling (fill human_relation / human_complete)."""
    rng = random.Random(seed)
    turns = read_jsonl(labels_path)
    rows = []
    for lang in LANGS:
        pool = [(t, p) for t in turns if t["lang"] == lang for p in t["partials"]
                if p["text"] != t["final_text"]]
        by_rel = defaultdict(list)
        for t, p in pool:
            by_rel[p["relation"]].append((t, p))
        take = []
        for rel in ("conflict", "same", "less"):  # oversample the rare, important class
            items = by_rel[rel]
            rng.shuffle(items)
            take += items[: n_per_lang // 3 + (n_per_lang % 3 if rel == "conflict" else 0)]
        rows += [{"id": t["id"], "lang": lang, "partial": p["text"], "final": t["final_text"],
                  "judge_complete": int(p["actionable"]), "judge_relation": p["relation"],
                  "human_complete": "", "human_relation": ""} for t, p in take]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def score_audit(csv_path: str) -> dict:
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

    with open(csv_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_relation"].strip()]
    if not rows:
        return {"n_labelled": 0}
    j = [r["judge_relation"] for r in rows]
    h = [r["human_relation"].strip().lower() for r in rows]
    tp = sum(a == "conflict" and b == "conflict" for a, b in zip(j, h, strict=True))
    out = {"n_labelled": len(rows), "accuracy": float(np.mean([a == b for a, b in zip(j, h, strict=True)])),
           "kappa": float(cohen_kappa_score(j, h)),
           "conflict_precision": tp / max(1, j.count("conflict")),
           "conflict_recall": tp / max(1, h.count("conflict"))}
    for lang in LANGS:
        sub = [(a, b) for r, a, b in zip(rows, j, h, strict=True) if r["lang"] == lang]
        if sub:
            out[f"accuracy_{lang}"] = float(np.mean([a == b for a, b in sub]))
    return out
