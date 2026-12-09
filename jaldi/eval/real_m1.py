"""M1 on real speech: late meaning-flip rate per language, with grouped bootstrap CIs and a
language-gap estimate. Also the judge audit (export a sample for hand labels, score it).

Definitions (all from labels.jsonl, no hand-set numbers):
  flip          some partial looked complete (actionable) but the judge says the final transcript conflicts
  late flip@k   a conflicting complete-looking partial exists that is missing only the last <=k words
Gap CI: each language's turns are bootstrapped independently, difference of means, 95% percentile CI.

Every conflict is also split by its CAUSE, from the text alone (no judge involved):
  prefix        the partial is an exact word prefix of the final transcript: the meaning changed because more
                words arrived (the linguistic effect the verb-final hypothesis is about)
  last_word     all words but the last match; the last word was cut off mid-way and mis-recognised (ASR artifact)
  revised       an earlier word was revised too (ASR artifact)
"""

from __future__ import annotations

import csv
import json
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


CAUSES = ("prefix", "last_word", "revised")


def prefix_status(partial: str, final: str) -> str:
    """How the partial's words relate to the final transcript's words (normalised tokens)."""
    p, f = tokens(partial), tokens(final)
    if not p or (len(p) <= len(f) and f[: len(p)] == p):
        return "prefix"
    if len(p) <= len(f) and f[: len(p) - 1] == p[:-1]:
        return "last_word"
    return "revised"


def _is_flip(p: dict, final: str, cause: str | None) -> bool:
    return bool(p["actionable"] and p["contradicts"]) and (cause is None or prefix_status(p["text"], final) == cause)


def flip(turn: dict, cause: str | None = None) -> bool:
    return any(_is_flip(p, turn["final_text"], cause) for p in turn["partials"])


def late_flip_time(turn: dict, ms: float = 1000.0, cause: str | None = None) -> bool:
    """A complete-looking conflicting partial within the last `ms` of speech. Time-based, so languages whose
    verb groups span several words (Hindi: 'nahi karni hai') are not penalised as a word count would."""
    se = float(turn.get("speech_end_ms") or turn["eot_ms"])
    return any(_is_flip(p, turn["final_text"], cause) and se - p["t_ms"] <= ms for p in turn["partials"])


def late_flip_frac(turn: dict, frac: float = 0.25, cause: str | None = None) -> bool:
    """A complete-looking conflicting partial in the last `frac` of the turn (first partial -> end of speech)."""
    se = float(turn.get("speech_end_ms") or turn["eot_ms"])
    t0 = turn["partials"][0]["t_ms"]
    span = max(1.0, se - t0)
    return any(_is_flip(p, turn["final_text"], cause) and (se - p["t_ms"]) / span <= frac for p in turn["partials"])


def late_flip(turn: dict, k: int, cause: str | None = None) -> bool:
    n_final = len(tokens(turn["final_text"]))
    for p in turn["partials"]:
        if _is_flip(p, turn["final_text"], cause):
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


def gap_ci_grouped(a: list[float], ga: list[str], b: list[float], gb: list[str], n: int = 1000,
                   seed: int = 0) -> tuple[float, float, float]:
    """mean(a) - mean(b), 95% CI from a cluster bootstrap: speakers (groups) are resampled with replacement
    within each language, so repeated turns of one speaker do not shrink the interval."""
    if not a or not b:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)

    def clusters(x, g):
        d = defaultdict(list)
        for v, k in zip(x, g, strict=True):
            d[k].append(v)
        return [np.asarray(v, float) for v in d.values()]

    ca, cb = clusters(a, ga), clusters(b, gb)

    def draw(cs):
        pick = rng.integers(0, len(cs), len(cs))
        tot = sum(cs[i].sum() for i in pick)
        cnt = sum(len(cs[i]) for i in pick)
        return tot / cnt

    d = [draw(ca) - draw(cb) for _ in range(n)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(np.mean(a) - np.mean(b)), float(lo), float(hi)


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
        groups = [t["speaker"] for t in ts]
        by_cause = {}
        for c in CAUSES:
            fc = [float(flip(t, c)) for t in ts]
            lc = [float(late_flip(t, 2, c)) for t in ts]
            lt = [float(late_flip_time(t, 1000.0, c)) for t in ts]
            lf = [float(late_flip_frac(t, 0.25, c)) for t in ts]
            series[lang][f"flip_{c}"], series[lang][f"late_flip_2_{c}"] = fc, lc
            series[lang][f"late_flip_1s_{c}"], series[lang][f"late_flip_q_{c}"] = lt, lf
            by_cause[c] = {"flip_rate": mean_ci(fc, cfg.bootstrap, cfg.seed),
                           "late_flip_rate_last2_words": mean_ci(lc, cfg.bootstrap, cfg.seed),
                           "late_flip_rate_last1s": mean_ci(lt, cfg.bootstrap, cfg.seed),
                           "late_flip_rate_last_quarter": mean_ci(lf, cfg.bootstrap, cfg.seed)}
        series[lang]["headroom_frac"] = [oracle_headroom(t, "l2") / max(1.0, t["eot_ms"] - t["partials"][0]["t_ms"])
                                         for t in ts]
        conf = [prefix_status(p["text"], t["final_text"]) for t in ts for p in t["partials"]
                if p["actionable"] and p["contradicts"]]
        # turn-level linguistic flips by conflict type (judge's type of the first such partial in the turn)
        ftype = []
        for t in ts:
            ty = next((p.get("conflict_type") or "untyped" for p in t["partials"]
                       if _is_flip(p, t["final_text"], "prefix")), None)
            ftype.append(ty)
        neg = [float(x == "negation") for x in ftype]
        series[lang]["flip_negation_prefix"] = neg
        rel = [p["relation"] for t in ts for p in t["partials"]]
        out["by_lang"][lang] = {
            "n_turns": len(ts), "n_speakers": len({t["speaker"] for t in ts}),
            "mean_final_words": float(np.mean([len(tokens(t["final_text"])) for t in ts])),
            "mean_wer_vs_reference": float(np.mean([t["wer"] for t in ts])),
            "meaning_flip_rate": mean_ci(flips, cfg.bootstrap, cfg.seed),
            "late_flip_rate_last1_word": mean_ci(l1, cfg.bootstrap, cfg.seed),
            "late_flip_rate_last2_words": mean_ci(l2, cfg.bootstrap, cfg.seed),
            "l2_headroom_ms_median": float(np.median([oracle_headroom(t, "l2") for t in ts])),
            # share of the turn (first partial -> end of turn) during which the meaning is already final
            "l2_headroom_frac_median": float(np.median([
                oracle_headroom(t, "l2") / max(1.0, t["eot_ms"] - t["partials"][0]["t_ms"]) for t in ts])),
            "l2_headroom_frac": mean_ci([oracle_headroom(t, "l2") / max(1.0, t["eot_ms"] - t["partials"][0]["t_ms"])
                                         for t in ts], cfg.bootstrap, cfg.seed),
            "mean_turn_ms": float(np.mean([t["eot_ms"] for t in ts])),
            "relation_share": {r: rel.count(r) / len(rel) for r in ("same", "less", "conflict")},
            "n_turns_per_speaker_max": max(groups.count(g) for g in set(groups)),
            "by_cause": by_cause,
            "conflict_partials_by_cause": {c: conf.count(c) for c in CAUSES},
            "linguistic_flip_turns_by_type": {k: ftype.count(k) for k in sorted({x for x in ftype if x})},
            "linguistic_negation_flip_rate": mean_ci(neg, cfg.bootstrap, cfg.seed),
        }
    spk = {lang: [t["speaker"] for t in turns if t["lang"] == lang] for lang in series}
    out["gap_ci_method"] = "cluster bootstrap over speakers within each language"
    if base_lang in series:
        for lang in series:
            if lang == base_lang:
                continue
            out["gap_vs_base"][lang] = {
                m: gap_ci_grouped(series[lang][m], spk[lang], series[base_lang][m], spk[base_lang],
                                  cfg.bootstrap, cfg.seed)
                for m in ("flip", "late_flip_1", "late_flip_2", "flip_prefix", "late_flip_2_prefix",
                          "late_flip_1s_prefix", "late_flip_q_prefix", "headroom_frac", "flip_negation_prefix")}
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


AUDIT_COLS = ("item", "lang", "partial", "final", "human_complete", "human_relation",
              "human2_complete", "human2_relation", "note")


def export_audit(labels_path: str, out_csv: str, n_per_lang: int = 100, seed: int = 0) -> int:
    """Blind, stratified sample of judged partials for hand labelling.

    The CSV the annotators see has NO judge output (avoids anchoring). The judge labels, the stratum of
    each item and every stratum's population size go to <out_csv>.key.json, which score_audit joins back.
    Strata = judge relation per language; 'conflict' is oversampled because it drives the flip metric,
    so scores are re-weighted by stratum size (Horvitz-Thompson) to estimate population accuracy/recall.
    Rows are shuffled so the annotator cannot infer the judge's label from the order.
    """
    rng = random.Random(seed)
    turns = read_jsonl(labels_path)
    rows, key, sizes = [], {}, {}
    for lang in LANGS:
        pool = [(t, p) for t in turns if t["lang"] == lang for p in t["partials"]
                if p["text"] != t["final_text"]]
        by_rel = defaultdict(list)
        for t, p in pool:
            by_rel[p["relation"]].append((t, p))
        for rel in ("conflict", "same", "less"):
            items = by_rel[rel]
            sizes[f"{lang}/{rel}"] = len(items)
            rng.shuffle(items)
            for t, p in items[: n_per_lang // 3 + (n_per_lang % 3 if rel == "conflict" else 0)]:
                rows.append({"lang": lang, "partial": p["text"], "final": t["final_text"]})
                key[len(rows) - 1] = {"turn": t["id"], "judge_relation": rel,
                                      "judge_complete": int(p["actionable"])}
    order = list(range(len(rows)))
    rng.shuffle(order)
    out_rows, out_key = [], {}
    for new_i, old_i in enumerate(order):
        item = f"a{new_i:04d}"
        out_rows.append({"item": item, **rows[old_i], **{c: "" for c in AUDIT_COLS[4:]}})
        out_key[item] = {**key[old_i], "lang": rows[old_i]["lang"]}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(AUDIT_COLS))
        w.writeheader()
        w.writerows(out_rows)
    with open(str(out_csv) + ".key.json", "w", encoding="utf-8") as f:
        json.dump({"labels": str(labels_path), "strata_sizes": sizes, "items": out_key}, f, indent=1)
    return len(out_rows)


def _weighted(rows: list[dict], sizes: dict, pred) -> float | None:
    """Population estimate of P(pred) from a stratified sample: each stratum weighted by its size."""
    tot, num = 0.0, 0.0
    by = defaultdict(list)
    for r in rows:
        by[f"{r['lang']}/{r['judge_relation']}"].append(r)
    for st, rs in by.items():
        n_pop = sizes.get(st, 0)
        tot += n_pop
        num += n_pop * float(np.mean([pred(r) for r in rs]))
    return num / tot if tot else None


def _scores(rows: list[dict], sizes: dict) -> dict:
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

    j = [r["judge_relation"] for r in rows]
    h = [r["human_relation"] for r in rows]
    tp_w = _weighted(rows, sizes, lambda r: r["judge_relation"] == "conflict" and r["human_relation"] == "conflict")
    hc_w = _weighted(rows, sizes, lambda r: r["human_relation"] == "conflict")
    jc = [r for r in rows if r["judge_relation"] == "conflict"]
    return {
        "n": len(rows),
        "accuracy_sample": float(np.mean([a == b for a, b in zip(j, h, strict=True)])),
        "accuracy_weighted": _weighted(rows, sizes, lambda r: r["judge_relation"] == r["human_relation"]),
        "kappa_sample": float(cohen_kappa_score(j, h)) if len(set(j) | set(h)) > 1 else None,
        "conflict_precision": float(np.mean([r["human_relation"] == "conflict" for r in jc])) if jc else None,
        "conflict_recall_weighted": (tp_w / hc_w) if hc_w else None,
        "human_conflict_rate_weighted": hc_w,
        "confusion_judge_x_human": {f"{a}->{b}": int(sum(x == a and y == b for x, y in zip(j, h, strict=True)))
                                    for a in ("same", "less", "conflict") for b in ("same", "less", "conflict")},
    }


def score_audit(csv_path: str) -> dict:
    """Judge vs human per language (weighted by stratum size), plus human-human agreement if a second
    annotator filled human2_relation on some rows."""
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

    with open(str(csv_path) + ".key.json", encoding="utf-8") as f:
        key = json.load(f)
    with open(csv_path, encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for r in raw:
        h = r.get("human_relation", "").strip().lower()
        if h not in ("same", "less", "conflict"):
            continue
        k = key["items"][r["item"]]
        rows.append({**k, "human_relation": h, "human2_relation": r.get("human2_relation", "").strip().lower()})
    if not rows:
        return {"n_labelled": 0}
    out = {"n_labelled": len(rows), "all": _scores(rows, key["strata_sizes"]),
           "by_lang": {lg: _scores([r for r in rows if r["lang"] == lg], key["strata_sizes"])
                       for lg in LANGS if any(r["lang"] == lg for r in rows)}}
    pair = [(r["human_relation"], r["human2_relation"]) for r in rows
            if r["human2_relation"] in ("same", "less", "conflict")]
    if pair:
        a, b = zip(*pair, strict=True)
        out["human_human"] = {"n": len(pair), "agreement": float(np.mean([x == y for x, y in pair])),
                              "kappa": float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else None}
    return out
