"""jaldi CLI. CPU smoke run:  python -m jaldi.cli all

GPU stages (Colab): corpus -> tts -> partials --mode audio -> label --extractor llm -> measure-ttr
then features -> train -> simulate -> report (CPU is fine for these).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .config import Config
from .io import read_json, read_jsonl, write_json, write_jsonl


def _gate(name: str, ok: bool, detail: str) -> None:
    print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} - {detail}")
    if not ok:
        print("Stopping. Log the failure in PROGRESS.md and fix before continuing.", file=sys.stderr)
        sys.exit(2)


def cmd_corpus(cfg: Config, args) -> None:
    from .corpus import lexicon as L
    from .corpus.generate import generate
    from .labels.rule_extractor import extract, same_action

    rows = generate(cfg)
    write_jsonl(cfg.data / "corpus.jsonl", rows)
    invalid = [r["id"] for r in rows if L.validate_action(r["scenario"], r["gold_action"])]
    rule_ok = sum(same_action(extract(r["final_text"], r["scenario"]), r["gold_action"]) for r in rows)
    counts = Counter((r["lang"], r["phenomenon"]) for r in rows)
    stats = {
        "n_turns": len(rows),
        "by_lang": dict(Counter(r["lang"] for r in rows)),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "phenomenon_by_lang": {lg: {p: counts[(lg, p)] for p in cfg.phenomenon_mix} for lg in cfg.lang_mix},
        "invalid_gold_actions": len(invalid),
        "rule_extractor_matches_gold_on_final_text": rule_ok / len(rows),
        "split_scenarios": {"val": cfg.val_scenarios, "test": cfg.test_scenarios},
    }
    write_json(cfg.results / "corpus_stats.json", stats)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    _gate("stage 1", len(rows) >= 1000 and not invalid,
          f"{len(rows)} turns, {len(invalid)} invalid gold actions")


def cmd_tts(cfg: Config, args) -> None:
    from .audio.assemble import assemble_all
    from .audio.tts import synthesize

    seg_dir, turn_dir = cfg.data / "audio" / "segments", cfg.data / "audio" / "turns"
    r = synthesize(str(cfg.data / "corpus.jsonl"), str(seg_dir), args.hinglish_script,
                   limit=args.limit, batch_size=args.batch_size, seed=cfg.seed)
    print(json.dumps(r, indent=1))
    if args.benchmark:
        return
    a = assemble_all(str(cfg.data / "corpus.jsonl"), str(seg_dir), str(turn_dir),
                     str(cfg.data / "timing.jsonl"), cfg, args.p_telephony)
    write_json(cfg.results / "tts_meta.json", {**r, **a})
    print(json.dumps(a, indent=1))


def cmd_partials(cfg: Config, args) -> None:
    if args.mode == "text_sim":
        from .asr.text_sim import simulate_turn

        recs = [simulate_turn(t, cfg) for t in read_jsonl(cfg.data / "corpus.jsonl")]
        write_jsonl(cfg.data / "partials.jsonl", recs)
        n = [len(r["partials"]) for r in recs]
        ok = all(r["partials"][-1]["text"] == r["final_text"] for r in recs)
        meta = {"mode": "text_sim", "turns": len(recs), "partials_per_turn_mean": sum(n) / len(n),
                "min": min(n), "max": max(n)}
        write_json(cfg.results / "partials_meta.json", meta)
        print(json.dumps(meta, indent=1))
        _gate("stage 3", ok and min(n) >= 3, "final partial equals final transcript; >=3 partials per turn")
        return
    from .asr.partials import audio_partials

    asr_by_lang = {"en": args.asr_en, "hi": args.asr_hi, "hinglish": args.asr_hinglish}
    r = audio_partials(str(cfg.data / "corpus.jsonl"), str(cfg.data / "timing.jsonl"),
                       str(cfg.data / "audio" / "turns"), str(cfg.data / "partials.jsonl"), cfg,
                       asr_by_lang, use_turn_detector=not args.no_turn_detector, limit=args.limit)
    write_json(cfg.results / "partials_meta.json", {"mode": "audio", "asr_by_lang": asr_by_lang, **r})
    print(json.dumps(r, indent=1))
    _gate("stage 3", r["final_partial_equals_full_clip"] >= 0.8,
          f"final partial == full-clip transcript on {r['final_partial_equals_full_clip']:.1%} of turns")


def cmd_label(cfg: Config, args) -> None:
    from .eval.m1 import m1_analysis
    from .labels.action_match import Extractor, label_with_vllm
    from .labels.build import build_labels

    llm_file = cfg.data / "llm_actions.jsonl"
    if args.extractor == "llm" and not llm_file.exists():
        r = label_with_vllm(str(cfg.data / "partials.jsonl"), str(cfg.data / "corpus.jsonl"),
                            str(llm_file), args.llm_model)
        print(json.dumps(r, indent=1))
    ex = Extractor(args.extractor, llm_file if args.extractor == "llm" else None)
    meta = build_labels(str(cfg.data / "corpus.jsonl"), str(cfg.data / "partials.jsonl"),
                        str(cfg.data / "labels.jsonl"), ex)
    meta["mode"] = read_json(cfg.results / "partials_meta.json")["mode"]
    write_json(cfg.results / "labels_meta.json", meta)
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    _gate("stage 4 (final action vs gold)", meta["final_action_matches_gold"] >= 0.9,
          f"{meta['final_action_matches_gold']:.1%} (needs >= 90%)")
    m1 = m1_analysis(read_jsonl(cfg.data / "labels.jsonl"), cfg)
    write_json(cfg.results / "m1.json", m1)
    print(json.dumps({k: {"meaning_flip": v["meaning_flip_rate"], "l2_headroom_median": v["l2_headroom_ms_median"]}
                      for k, v in m1["by_lang"].items()}, indent=1))


def cmd_features(cfg: Config, args) -> None:
    from .features.build import build_features

    df = build_features(read_jsonl(cfg.data / "labels.jsonl"))
    df.to_csv(cfg.data / "features.csv.gz", index=False)
    print(f"features: {df.shape[0]} rows x {df.shape[1]} cols")


def cmd_encoder(cfg: Config, args) -> None:
    import pandas as pd

    from .models.text_encoder import train_text_encoder

    turns = read_jsonl(cfg.data / "labels.jsonl")
    rows = pd.DataFrame([{"id": t["id"], "idx": i, "split": t["split"], "text": p["text"],
                          "l1": p["l1"], "l2": p["l2"]} for t in turns for i, p in enumerate(t["partials"])])
    train_text_encoder(rows, str(cfg.data / "enc_scores.csv"), args.encoder_model, args.epochs, cfg.seed)


def cmd_train(cfg: Config, args) -> None:
    import pandas as pd

    from .models.train import train_all

    df = pd.read_csv(cfg.data / "features.csv.gz")
    preds, out = train_all(df, cfg, str(cfg.data / "enc_scores.csv"))
    preds.to_csv(cfg.data / "preds.csv", index=False)
    write_json(cfg.results / "model.json", out)
    for lab, r in out["labels"].items():
        print(f"{lab}: AUROC {r['auroc_ci']}  ECE {r['ece_test']:.3f}  gate={r['gate']['passed']}")
    if not all(r["gate"]["passed"] for r in out["labels"].values()):
        print("[gate] stage 6: FAIL - model does not beat the best heuristic with non-overlapping CIs. "
              "Reported as is; analyze before claiming anything.")


def cmd_simulate(cfg: Config, args) -> None:
    import pandas as pd

    from .sim.baselines import run_sweep

    ttr_file = cfg.data / "ttr.json"
    if ttr_file.exists():
        cfg.time_to_ready_ms = float(read_json(ttr_file)["ttr_ms_p50"])
        print(f"using measured time-to-ready p50 = {cfg.time_to_ready_ms:.0f} ms")
    res = run_sweep(read_jsonl(cfg.data / "labels.jsonl"), pd.read_csv(cfg.data / "preds.csv"), cfg)
    res["time_to_ready_source"] = "measured (data/ttr.json)" if ttr_file.exists() else "assumed (config)"
    write_json(cfg.results / "policy.json", res)
    for lab, s in res["selected"]["l2"][str(cfg.waste_budgets[0])].items():
        if s.get("param") is not None:
            print(f"L2 budget {cfg.waste_budgets[0]} | {lab} (param {s['param']:g}): "
                  f"saved {s['test']['all']['mean_saved_ms']:.0f} ms, wasted {s['test']['all']['wasted_per_turn']:.2f}/turn")


def cmd_report(cfg: Config, args) -> None:
    from .eval.report import build_report

    s = build_report(cfg, args.readme)
    print("\n".join(s["verdicts"]))


def cmd_measure_ttr(cfg: Config, args) -> None:
    from .sim.ttr import measure_ttr

    r = measure_ttr(args.llm_model)
    write_json(cfg.data / "ttr.json", r)
    write_json(cfg.results / "ttr.json", r)
    print(json.dumps(r, indent=1))


def cmd_script_check(cfg: Config, args) -> None:
    from .asr.partials import script_check

    r = script_check(str(cfg.data / "corpus.jsonl"), str(cfg.data / "audio" / "script_check"), args.n)
    write_json(cfg.results / "script_check.json", r)
    print(json.dumps(r, indent=1))


def cmd_real_prepare(cfg: Config, args) -> None:
    from .real import sources as S

    out = str(cfg.data)
    old = read_jsonl(cfg.data / "manifest.jsonl") if args.append and (cfg.data / "manifest.jsonl").exists() else []
    if args.source == "local":
        meta = S.prepare_local(args.path, out, cfg.seed, args.channel_8k)
    elif args.source == "spokenwoz-hf":
        meta = S.prepare_spokenwoz_hf(args.path or S.DEFAULT_ANN, out, args.per_lang, cfg.seed, channel_8k=args.channel_8k)
    elif args.source == "spokenwoz":
        meta = S.prepare_spokenwoz(args.path, out, args.per_lang, cfg.seed, channel_8k=args.channel_8k)
    else:
        override = {k: v for k, v in {
            "dataset": args.dataset, "config": args.config_name, "split": args.split,
            "audio": args.audio_col, "text": args.text_col, "speaker": args.speaker_col,
            "task": args.task_col, "duration": args.duration_col}.items() if v}
        if args.source == "custom-hf" and not (args.dataset and args.audio_col and args.text_col
                                               and args.speaker_col and args.split):
            raise SystemExit("custom-hf needs --dataset --split --audio-col --text-col --speaker-col "
                             "(a speaker id is required for speaker-disjoint splits)")
        meta = S.prepare_hf(args.source, out, args.per_lang, cfg.seed, tasks=args.tasks,
                            channel_8k=args.channel_8k, lang=args.lang, override=override)
    if old:
        new = read_jsonl(cfg.data / "manifest.jsonl")
        ids = {r["id"] for r in new}
        meta = S._write_manifest([r for r in old if r["id"] not in ids] + new, out, {"appended": True})
    write_json(cfg.results / "real_manifest_meta.json", meta)
    print(json.dumps(meta, indent=1, ensure_ascii=False))


def cmd_real_partials(cfg: Config, args) -> None:
    from .asr.real_partials import real_partials

    asr = {"en": args.asr_en, "hi": args.asr_hi, "hinglish": args.asr_hinglish}
    r = real_partials(str(cfg.data / "manifest.jsonl"), str(cfg.data / "wav"), str(cfg.data / "partials.jsonl"),
                      cfg, asr, not args.no_turn_detector, limit=args.limit)
    r["asr"] = asr
    write_json(cfg.results / "real_partials_meta.json", r)
    print(json.dumps(r, indent=1))
    _gate("real stage 3 (final partial == full-clip transcript)", r["final_partial_equals_full_clip"] >= 0.8,
          f"{r['final_partial_equals_full_clip']:.1%} (needs >= 80%)")


def _judge(args, cfg: Config):
    from .labels import real_judge as RJ

    if args.judge == "openai":
        if not args.llm_model:
            raise SystemExit("--judge openai needs --llm-model, e.g. the exact GPT model id your key can use")
        return RJ.OpenAIJudge(args.llm_model, str(cfg.data / "judge_cache_openai.jsonl"), args.workers)
    if args.judge == "hf":
        return RJ.HFJudge(args.llm_model or "Qwen/Qwen2.5-7B-Instruct")
    if args.judge == "vllm":
        return RJ.LLMJudge(args.llm_model or "Qwen/Qwen2.5-7B-Instruct")
    if args.judge == "count":
        return RJ.CountingJudge()
    return RJ.LexicalJudge()


def _tagged(name: str, tag: str | None) -> str:
    stem, ext = name.rsplit(".", 1)
    return f"{stem}_{tag}.{ext}" if tag else name


def cmd_real_peek(cfg: Config, args) -> None:
    """Print random reference transcripts per language and task (to check that rows are complete turns)."""
    import random
    from collections import defaultdict

    by = defaultdict(list)
    for r in read_jsonl(cfg.data / "manifest.jsonl"):
        by[(r["lang"], r.get("task", "open"))].append(r)
    rng = random.Random(0)
    for (lang, task), rs in sorted(by.items()):
        print(f"\n=== {lang} / {task}: {len(rs)} turns")
        for r in rng.sample(rs, min(args.n, len(rs))):
            print(f"  [{r['duration_s']:.1f}s] {r['text']}")


def cmd_real_stable(cfg: Config, args) -> None:
    from .asr.real_partials import stable_partials

    r = stable_partials(str(cfg.data / "partials.jsonl"), str(cfg.data / "partials_stable.jsonl"))
    write_json(cfg.results / "real_partials_stable_meta.json", r)
    print(json.dumps(r, indent=1))


def cmd_real_oracle(cfg: Config, args) -> None:
    from .asr.align import CTCAligner
    from .asr.real_partials import oracle_partials

    langs = {r["lang"] for r in read_jsonl(cfg.data / "manifest.jsonl")}
    hi = CTCAligner(args.aligner_hi) if langs & {"hi", "hinglish"} else None
    aligners = {"en": CTCAligner(args.aligner_en, upper=True)} if "en" in langs else {}
    if hi:
        aligners.update({"hi": hi, "hinglish": hi})
    r = oracle_partials(str(cfg.data / "manifest.jsonl"), str(cfg.data / "wav"),
                        str(cfg.data / "partials_oracle.jsonl"), cfg, aligners, args.min_score)
    write_json(cfg.results / "real_partials_oracle_meta.json", r)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    _gate("oracle alignment (share of turns aligned)", r["turns"] >= 0.8 * len(read_jsonl(cfg.data / "manifest.jsonl")),
          f"{r['turns']} turns aligned, dropped {r['dropped']}")


def cmd_real_complete(cfg: Config, args) -> None:
    """Ask the judge model whether each reference transcript is a complete utterance (same rule for all languages)."""
    from collections import Counter

    from .io import write_jsonl
    from .labels.real_judge import COMPLETE_PROMPT, COMPLETE_VERSION, CompletenessJudge

    (cfg.results / f"complete_prompt_{COMPLETE_VERSION}.txt").write_text(COMPLETE_PROMPT, encoding="utf-8")
    rows = read_jsonl(cfg.data / "manifest.jsonl")
    j = CompletenessJudge(args.llm_model, str(cfg.data / "judge_cache_openai.jsonl"), args.workers)
    ok = j.check([r["text"] for r in rows])
    write_jsonl(cfg.data / "final_complete.jsonl", [{"id": r["id"], "lang": r["lang"], "complete": bool(c)}
                                                    for r, c in zip(rows, ok, strict=True)])
    by = Counter((r["lang"], bool(c)) for r, c in zip(rows, ok, strict=True))
    res = {lg: {"complete": by[(lg, True)], "cut_off": by[(lg, False)],
                "cut_off_share": round(by[(lg, False)] / max(1, by[(lg, True)] + by[(lg, False)]), 3)}
           for lg in sorted({r["lang"] for r in rows})}
    res["prompt_version"], res["parse_failures"] = COMPLETE_VERSION, j.parse_failures
    write_json(cfg.results / "final_complete_meta.json", res)
    print(json.dumps(res, indent=1))


def _sample_pairs(labels_path, n: int, seed: int = 0) -> list[dict]:
    """Stratified sample of judged (partial, final) pairs: every conflict plus a random share of the rest."""
    import random

    rng = random.Random(seed)
    seen, conf, rest = set(), [], []
    for t in read_jsonl(labels_path):
        for p in t["partials"]:
            key = (p["text"], t["final_text"])
            if key in seen or p["text"] == t["final_text"]:
                continue
            seen.add(key)
            row = {"lang": t["lang"], "partial": p["text"], "final": t["final_text"], "relation": p["relation"],
                   "complete": bool(p["actionable"])}
            (conf if p["relation"] == "conflict" else rest).append(row)
    rng.shuffle(conf)
    rng.shuffle(rest)
    return (conf[: n // 3] + rest)[:n]


def _agreement(rows: list[dict], other: list) -> dict:
    import numpy as np
    from sklearn.metrics import cohen_kappa_score

    a = [r["relation"] for r in rows]
    b = [j.relation for j in other]
    out = {"n": len(rows), "agreement": float(np.mean([x == y for x, y in zip(a, b, strict=True)])),
           "kappa": float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else None,
           "confusion": dict(Counter(f"{x}->{y}" for x, y in zip(a, b, strict=True)))}
    for lg in sorted({r["lang"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lg]
        out[f"agreement_{lg}"] = float(np.mean([a[i] == b[i] for i in idx]))
        ca = [i for i in idx if a[i] == "conflict"]
        out[f"conflict_kept_{lg}"] = (float(np.mean([b[i] == "conflict" for i in ca])) if ca else None)
    return out


def cmd_real_robust(cfg: Config, args) -> None:
    """Judge robustness on a sample of the oracle labels: GPT re-asked (self-consistency) and an open model."""
    from .labels import real_judge as RJ

    labels = cfg.data / _tagged("labels.jsonl", args.tag)
    rows = _sample_pairs(labels, args.n)
    pairs = [(r["partial"], r["final"]) for r in rows]
    res = {"labels": str(labels), "sample": len(rows)}
    if args.llm_model:
        class Rep(RJ.OpenAIJudge):
            pv = RJ.PROMPT_VERSION + "-rep2"  # separate cache entries: a genuinely second request

        j = Rep(args.llm_model, str(cfg.data / "judge_cache_openai.jsonl"), args.workers)
        res["gpt_self_consistency"] = _agreement(rows, j.batch(pairs))
        print(json.dumps(res["gpt_self_consistency"], indent=1))
    if args.open_model:
        j2 = RJ.HFJudge(args.open_model)
        res["open_judge"] = {"model": args.open_model, **_agreement(rows, j2.batch(pairs)),
                             "parse_failures": j2.parse_failures}
        print(json.dumps(res["open_judge"], indent=1))
    write_json(cfg.results / _tagged("judge_robustness.json", args.tag), res)


def cmd_real_status(cfg: Config, args) -> None:
    """What is saved so far, so day 2 can start from the files alone."""
    from pathlib import Path as _P

    def n_lines(f):
        return sum(1 for _ in open(f, encoding="utf-8")) if _P(f).exists() else 0

    rows = [("manifest (turns)", cfg.data / "manifest.jsonl"), ("whisper partials", cfg.data / "partials.jsonl"),
            ("stable partials", cfg.data / "partials_stable.jsonl"), ("oracle partials", cfg.data / "partials_oracle.jsonl"),
            ("completeness", cfg.data / "final_complete.jsonl"), ("labels asr", cfg.data / "labels.jsonl"),
            ("labels stable", cfg.data / "labels_stable.jsonl"), ("labels oracle", cfg.data / "labels_oracle.jsonl"),
            ("judge cache (all OpenAI replies)", cfg.data / "judge_cache_openai.jsonl")]
    print("== saved data")
    for name, f in rows:
        print(f"  {'OK ' if _P(f).exists() else '-- '} {name:34s} {n_lines(f):>7} lines  {f}")
    print("== saved results")
    for f in sorted(_P(cfg.results).glob("*.json")):
        print(f"  OK  {f.name}")
    for f in sorted(_P(cfg.data).glob("judge_audit*.csv")):
        print(f"  OK  audit sheet {f.name}")


def cmd_real_summary(cfg: Config, args) -> None:
    """All headline numbers in one file: results/summary.json."""
    from pathlib import Path as _P

    out = {}
    for name in ("oracle", None, "stable"):
        f = cfg.results / _tagged("m1_real.json", name)
        if not _P(f).exists():
            continue
        m = json.loads(_P(f).read_text())
        cond = name or "asr"
        out[cond] = {"by_lang": {lg: {
            "n_turns": v["n_turns"], "n_speakers": v["n_speakers"], "mean_turn_ms": v.get("mean_turn_ms"),
            "flip_linguistic": v["by_cause"]["prefix"]["flip_rate"],
            "late_flip_last1s_linguistic": v["by_cause"]["prefix"].get("late_flip_rate_last1s"),
            "negation_flip": v.get("linguistic_negation_flip_rate"),
            "flip_types": v.get("linguistic_flip_turns_by_type"),
            "headroom_share": v.get("l2_headroom_frac"), "flip_all_causes": v["meaning_flip_rate"]}
            for lg, v in m["by_lang"].items()},
            "gap_vs_en": m.get("gap_vs_base"), "gap_ci_method": m.get("gap_ci_method")}
    for extra in ("final_complete_meta.json", "judge_robustness_oracle.json", "real_partials_meta.json",
                  "real_partials_oracle_meta.json"):
        f = cfg.results / extra
        if _P(f).exists():
            out[extra.removesuffix(".json")] = json.loads(_P(f).read_text())
    write_json(cfg.results / "summary.json", out)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])


def cmd_real_label(cfg: Config, args) -> None:
    from .labels.real_judge import PROMPT, PROMPT_VERSION, build_real_labels

    (cfg.results / f"judge_prompt_{PROMPT_VERSION}.txt").write_text(PROMPT, encoding="utf-8")  # paper appendix
    judge = _judge(args, cfg)
    tag = args.tag if args.tag is not None else (None if args.partials == "asr" else args.partials)
    args.tag = tag
    src = cfg.data / ("partials.jsonl" if args.partials == "asr" else f"partials_{args.partials}.jsonl")
    labels = cfg.data / _tagged("labels.jsonl", tag)
    if args.judge == "count":
        labels = cfg.data / _tagged("labels_dryrun.jsonl", tag)
    meta = build_real_labels(str(cfg.data / "manifest.jsonl"), str(src), str(labels), judge, args.max_wer,
                             complete_path=str(cfg.data / "final_complete.jsonl"))
    meta["condition"] = args.partials
    if args.judge == "count":
        r = {"judge_calls": judge.n_calls, "prompt_chars": judge.prompt_chars,
             "shared_prefix_chars": getattr(judge, "prefix_chars", None),
             "approx_input_tokens": judge.prompt_chars // 4, "approx_output_tokens": judge.n_calls * 20,
             "turns": meta["n_turns"]}
        write_json(cfg.results / _tagged("judge_dryrun.json", tag), r)
        print(json.dumps(r, indent=1))
        return
    write_json(cfg.results / _tagged("labels_meta.json", args.tag), {**meta, "mode": "audio_real"})
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    _m1(cfg, labels, args.tag, {"kind": meta["judge"], "model": meta["judge_model"]})


def _m1(cfg: Config, labels, tag, judge_info) -> None:
    from .eval.real_m1 import real_m1

    m1 = real_m1(read_jsonl(labels), cfg)
    m1["judge"] = judge_info
    write_json(cfg.results / _tagged("m1_real.json", tag), m1)
    for lang, v in m1["by_lang"].items():
        c = v["by_cause"]
        print(f"{lang}: n={v['n_turns']}  flip all={v['meaning_flip_rate'][0]:.3f}  "
              f"linguistic(prefix)={c['prefix']['flip_rate'][0]:.3f}  "
              f"asr last-word={c['last_word']['flip_rate'][0]:.3f}  asr revised={c['revised']['flip_rate'][0]:.3f}  "
              f"| late linguistic: <=2w={c['prefix']['late_flip_rate_last2_words'][0]:.3f} "
              f"last1s={c['prefix']['late_flip_rate_last1s'][0]:.3f} lastQ={c['prefix']['late_flip_rate_last_quarter'][0]:.3f}  "
              f"conflict partials by cause={v['conflict_partials_by_cause']}  "
              f"headroom median={v['l2_headroom_ms_median']:.0f} ms, mean share of turn="
              f"{v['l2_headroom_frac'][0]:.2f} [{v['l2_headroom_frac'][1]:.2f}, {v['l2_headroom_frac'][2]:.2f}], "
              f"mean turn={v['mean_turn_ms']:.0f} ms  flip types={v['linguistic_flip_turns_by_type']}")
    for lang, g in m1["gap_vs_base"].items():
        for m, name in (("flip_prefix", "flip (linguistic)"), ("late_flip_1s_prefix", "late flip last 1 s"),
                        ("flip_negation_prefix", "negation flip"), ("headroom_frac", "headroom share")):
            x = g[m]
            print(f"gap {lang}-en {name}: {x[0]:+.3f} CI [{x[1]:+.3f}, {x[2]:+.3f}]")


def cmd_real_m1(cfg: Config, args) -> None:
    """Recompute M1 from existing labels (no judge calls)."""
    _m1(cfg, cfg.data / _tagged("labels.jsonl", args.tag), args.tag, {"recomputed": True})


def cmd_real_audit(cfg: Config, args) -> None:
    from .eval.real_m1 import export_audit, score_audit

    if args.score:
        r = score_audit(args.score)
        write_json(cfg.results / _tagged("judge_audit.json", args.tag), r)
        print(json.dumps(r, indent=1))
    else:
        out = args.out or str(cfg.data / _tagged("judge_audit.csv", args.tag))
        from .labels.real_judge import GUIDELINES, PROMPT_VERSION

        n = export_audit(str(cfg.data / _tagged("labels.jsonl", args.tag)), out, args.n)
        guide = Path(out).with_name(f"annotation_guidelines_{PROMPT_VERSION}.md")
        guide.write_text("# Annotation guidelines (identical to the judge's instructions)\n\n```\n"
                         + GUIDELINES.split("Reply with one JSON")[0].strip() + "\n```\n", encoding="utf-8")
        print(f"guidelines for annotators: {guide}")
        print(f"wrote {n} rows to {out} (blind: no judge labels; the key is in {out}.key.json, do not open it "
              "before labelling). Fill human_relation (same|less|conflict) and human_complete (1|0), "
              "then run again with --score FILE")


def cmd_all(cfg: Config, args) -> None:
    args.mode, args.extractor = "text_sim", "rule"
    for f in (cmd_corpus, cmd_partials, cmd_label, cmd_features, cmd_train, cmd_simulate, cmd_report):
        print(f"\n===== {f.__name__.removeprefix('cmd_')} =====")
        f(cfg, args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="jaldi")
    ap.add_argument("--config", default=None, help="JSON overriding Config fields")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None, help="e.g. results/real to keep the real track separate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("corpus")
    p = sub.add_parser("tts")
    p.add_argument("--hinglish-script", choices=["roman", "mixed"], default="roman")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--benchmark", action="store_true", help="synthesize only (use with --limit 20)")
    p.add_argument("--p-telephony", type=float, default=0.5)
    p = sub.add_parser("script-check")
    p.add_argument("--n", type=int, default=10)
    p = sub.add_parser("partials")
    p.add_argument("--mode", choices=["text_sim", "audio"], default="text_sim")
    p.add_argument("--asr-en", default="whisper")
    p.add_argument("--asr-hi", default="whisper", choices=["whisper", "indicconformer"])
    p.add_argument("--asr-hinglish", default="whisper")
    p.add_argument("--no-turn-detector", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("label")
    p.add_argument("--extractor", choices=["rule", "llm"], default="rule")
    p.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    sub.add_parser("features")
    p = sub.add_parser("encoder")
    p.add_argument("--encoder-model", default="google/muril-base-cased")
    p.add_argument("--epochs", type=int, default=2)
    sub.add_parser("train")
    sub.add_parser("simulate")
    p = sub.add_parser("report")
    p.add_argument("--readme", default="README.md")
    p = sub.add_parser("measure-ttr")
    p.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    p = sub.add_parser("real-prepare", help="real speech -> data/manifest.jsonl + wav/")
    p.add_argument("--source", required=True, help="indicvoices-hi | spokenwoz-hf | spokenwoz | local | custom-hf")
    p.add_argument("--path", default=None, help="local: folder; spokenwoz: folder; spokenwoz-hf: annotations JSON, default = data.json from the HF text repo")
    p.add_argument("--per-lang", type=int, default=1500)
    p.add_argument("--tasks", nargs="*", default=None, help="keep only these task_name values")
    p.add_argument("--lang", default=None, help="force the language tag (e.g. en)")
    p.add_argument("--channel-8k", action="store_true", help="band-limit to telephone bandwidth")
    p.add_argument("--append", action="store_true", help="add to an existing manifest (e.g. English after Hindi)")
    for a in ("dataset", "config-name", "split", "audio-col", "text-col", "speaker-col", "task-col", "duration-col"):
        p.add_argument(f"--{a}", default=None, help="override / define the HF dataset columns")
    p = sub.add_parser("real-partials")
    p.add_argument("--asr-en", default="whisper")
    p.add_argument("--asr-hi", default="whisper", choices=["whisper", "indicconformer"])
    p.add_argument("--asr-hinglish", default="whisper")
    p.add_argument("--no-turn-detector", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("real-peek", help="print random transcripts per language/task")
    p.add_argument("--n", type=int, default=12)
    p = sub.add_parser("real-stable", help="condition B: ASR partials minus the unstable last word")
    p = sub.add_parser("real-oracle", help="condition A: reference words timed by CTC forced alignment")
    p.add_argument("--aligner-en", default="facebook/wav2vec2-base-960h")
    p.add_argument("--aligner-hi", default="ai4bharat/indicwav2vec-hindi")
    p.add_argument("--min-score", type=float, default=-3.0, help="drop turns whose mean frame log-prob is lower")
    p = sub.add_parser("real-complete", help="drop cut-off reference turns (same LLM check for every language)")
    p.add_argument("--llm-model", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("real-robust", help="judge self-consistency (GPT re-asked) and an open second judge")
    p.add_argument("--tag", default="oracle")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--llm-model", default=None)
    p.add_argument("--open-model", default=None)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("real-summary", help="collect headline numbers into results/summary.json")
    p = sub.add_parser("real-status", help="list what is saved (data + results)")
    p = sub.add_parser("real-label")
    p.add_argument("--judge", choices=["openai", "hf", "vllm", "lexical", "count"], default="openai",
                   help="count = dry run: number of judge calls and approx tokens, no API use")
    p.add_argument("--llm-model", default=None, help="openai: exact model id (required); hf/vllm: HF repo id")
    p.add_argument("--partials", choices=["asr", "stable", "oracle"], default="asr",
                   help="asr = Whisper prefixes; stable = asr minus the unstable last word; oracle = reference "
                        "words timed by forced alignment (no ASR)")
    p.add_argument("--tag", default=None, help="output suffix; defaults to the condition name (none for asr). "
                                               "Use e.g. 'open' for a second judge")
    p.add_argument("--workers", type=int, default=8, help="parallel API requests (openai)")
    p.add_argument("--max-wer", type=float, default=0.6)
    p = sub.add_parser("real-m1", help="recompute M1 from existing labels, no judge calls")
    p.add_argument("--tag", default=None)
    p = sub.add_parser("real-audit")
    p.add_argument("--tag", default=None, help="which judge's labels to audit (matches real-label --tag)")
    p.add_argument("--n", type=int, default=100, help="rows per language to export")
    p.add_argument("--out", default=None)
    p.add_argument("--score", default=None, help="score a hand-labelled audit csv")
    p = sub.add_parser("all", help="CPU smoke run: template corpus + simulated partials + rule labels")
    p.add_argument("--readme", default="README.md")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.results_dir:
        cfg.results_dir = args.results_dir
    cfg.data.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.results / "config.json")
    {
        "corpus": cmd_corpus, "tts": cmd_tts, "script-check": cmd_script_check,
        "partials": cmd_partials, "label": cmd_label, "features": cmd_features,
        "encoder": cmd_encoder, "train": cmd_train, "simulate": cmd_simulate,
        "report": cmd_report, "measure-ttr": cmd_measure_ttr, "all": cmd_all,
        "real-prepare": cmd_real_prepare, "real-partials": cmd_real_partials,
        "real-label": cmd_real_label, "real-audit": cmd_real_audit, "real-m1": cmd_real_m1, "real-stable": cmd_real_stable, "real-peek": cmd_real_peek, "real-complete": cmd_real_complete,
        "real-robust": cmd_real_robust, "real-summary": cmd_real_summary,
        "real-status": cmd_real_status,
        "real-oracle": cmd_real_oracle,
    }[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
