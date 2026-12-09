"""Prefix-ASR partials for real recorded turns (same partial format as the TTS pipeline).

End of turn = end of the last speech frame (energy VAD) + endpoint delay, the same definition as
the synthetic track, so numbers are comparable. Clips are padded with digital silence up to that
time. Only the partial ASR sees the audio prefix; the reference transcript is used for the WER gate
only and never reaches a feature or a label.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..audio.prosody import FRAME_MS, vad
from ..config import Config
from ..io import read_jsonl, write_jsonl
from ..text import normalize
from .partials import SR, WHISPER_LANG, IndicConformerASR, WhisperASR, prefix_partials


def speech_end_ms(wav: np.ndarray) -> float:
    idx = np.where(vad(wav, SR))[0]
    return float((idx[-1] + 1) * FRAME_MS) if len(idx) else 0.0


def pad_to(wav: np.ndarray, eot_ms: float) -> np.ndarray:
    need = int(eot_ms / 1000 * SR) - len(wav)
    return np.concatenate([wav, np.zeros(max(0, need), np.float32)]) if need > 0 else wav[: int(eot_ms / 1000 * SR)]


def turn_partials(wav: np.ndarray, engine, asr_lang: str, td, cfg: Config, batch_size: int = 32):
    """(partials, speech_end_ms, eot_ms) for one clip. Pure function of the audio and the engines."""
    se = speech_end_ms(wav)
    eot = se + cfg.endpoint_delay_ms
    wav = pad_to(wav, eot)
    return prefix_partials(wav, eot, engine, asr_lang, td, cfg.partial_step_ms, batch_size), se, eot, wav


def real_partials(manifest_path: str, wav_dir: str, out_path: str, cfg: Config, asr_by_lang: dict[str, str],
                  use_turn_detector: bool = True, batch_size: int = 32, limit: int | None = None) -> dict:
    import soundfile as sf  # noqa: PLC0415

    rows = read_jsonl(manifest_path)[: limit or None]
    engines = {n: (WhisperASR() if n == "whisper" else IndicConformerASR()) for n in set(asr_by_lang.values())}
    td = None
    if use_turn_detector:
        from ..features.turn_detector import TurnDetector  # noqa: PLC0415

        td = TurnDetector()
    import json  # noqa: PLC0415
    import time  # noqa: PLC0415

    # Resumable: every finished turn is appended to a work file at once, so a disconnect loses at most one
    # turn. A re-run skips turns already there (same manifest ids); the final file is written at the end.
    work = Path(str(out_path) + ".work")
    ids = {r["id"] for r in rows}
    records = [x for x in read_jsonl(work) if x["id"] in ids] if work.exists() else []
    done = {x["id"] for x in records}
    if done:
        print(f"[partials] resuming: {len(done)} turns already done", flush=True)
    skipped = 0
    t0, n_new = time.time(), 0
    todo = [r for r in rows if r["id"] not in done]
    for k, r in enumerate(todo, 1):
        rows_k = k
        if rows_k == 1 or rows_k % 10 == 0 or rows_k == len(todo):
            el = time.time() - t0
            eta = el / max(rows_k - 1, 1) * (len(todo) - rows_k + 1) if rows_k > 1 else 0
            print(f"[partials] turn {len(done) + rows_k}/{len(rows)}  elapsed {el / 60:.1f} min  "
                  f"eta {eta / 60:.1f} min", flush=True)
        wav, sr = sf.read(Path(wav_dir) / r["wav"], dtype="float32")
        assert sr == SR
        name = asr_by_lang[r["lang"]]
        lang = WHISPER_LANG[r["lang"]]
        partials, se, eot, padded = turn_partials(wav, engines[name], lang, td, cfg, batch_size)
        if not partials:
            skipped += 1
            continue
        rec = {"id": r["id"], "mode": "audio_real", "asr": name, "eot_ms": eot,
               "speech_end_ms": se, "final_text": partials[-1]["text"],
               "full_clip_text": engines[name]([padded], lang)[0][0], "partials": partials}
        records.append(rec)
        n_new += 1
        with work.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    order = {r["id"]: i for i, r in enumerate(rows)}
    records.sort(key=lambda x: order[x["id"]])
    write_jsonl(out_path, records)
    agree = np.mean([normalize(x["final_text"]) == normalize(x["full_clip_text"]) for x in records]) if records else 0
    return {"turns": len(records), "skipped_no_partials": skipped,
            "partials_per_turn": float(np.mean([len(x["partials"]) for x in records])) if records else 0,
            "final_partial_equals_full_clip": float(agree)}


# ---- condition A: oracle partials (no ASR) and condition B: stable partials (ASR minus the last word) ----

def oracle_from_words(timed: list[tuple[str, float, float]], eot_ms: float, step_ms: int,
                      wav: np.ndarray | None = None) -> list[dict]:
    """Partial at time t = the reference words whose end time is <= t. Same time grid as the ASR partials.

    The last partial (at end of turn) always holds every word. Partials before the first finished word
    are skipped, as the ASR condition skips prefixes with too little speech. With `wav`, each partial also
    gets the acoustic fields the pause / silence baselines read (from the audio prefix only).
    """
    from ..audio.prosody import silence_and_speech_ms  # noqa: PLC0415

    out, prev = [], None
    times = list(np.arange(step_ms, eot_ms, step_ms)) + [eot_ms]
    for t in times:
        words = [w for w, _, e in timed if e <= t] if t < eot_ms else [w for w, _, _ in timed]
        if not words:
            continue
        text = " ".join(words)
        p = {"t_ms": float(t), "text": text, "changed": text != prev}
        if wav is not None:
            sil, sp = silence_and_speech_ms(wav[: int(t / 1000 * SR)], SR)
            p.update({"silence_ms": sil, "speech_ms": sp})
        out.append(p)
        prev = text
    return out


def stable_partials(in_path: str, out_path: str) -> dict:
    """Condition B: every ASR partial before end of turn loses its last word (production systems mark the
    word still being spoken as unstable). Partials left empty are dropped; the end-of-turn partial is kept whole."""
    recs = read_jsonl(in_path)
    out, dropped_empty = [], 0
    for r in recs:
        parts = []
        for p in r["partials"]:
            if p["t_ms"] < r["eot_ms"]:
                ws = p["text"].split()
                if len(ws) <= 1:
                    dropped_empty += 1
                    continue
                p = {**p, "text": " ".join(ws[:-1])}
            parts.append(p)
        out.append({**r, "mode": "audio_real_stable", "partials": parts})
    write_jsonl(out_path, out)
    return {"turns": len(out), "partials_dropped_empty": dropped_empty,
            "partials_per_turn": float(np.mean([len(x["partials"]) for x in out])) if out else 0}


def oracle_partials(manifest_path: str, wav_dir: str, out_path: str, cfg: Config, aligners: dict,
                    min_score: float = -3.0) -> dict:
    """Condition A: partials from the reference transcript, timed by CTC forced alignment.

    aligners: {lang: CTCAligner}. End of turn uses the same VAD rule as the ASR condition, so both
    conditions share one time grid. Turns whose alignment fails or scores below min_score (mean
    log-prob per frame) are dropped and counted.
    """
    import soundfile as sf  # noqa: PLC0415

    from ..text import tokens  # noqa: PLC0415

    recs, why, scores, interp = [], {}, [], 0
    rows = read_jsonl(manifest_path)
    for k, r in enumerate(rows, 1):
        if k == 1 or k % 50 == 0 or k == len(rows):
            print(f"[oracle] turn {k}/{len(rows)}", flush=True)
        wav, sr = sf.read(Path(wav_dir) / r["wav"], dtype="float32")
        words = r["text"].split()
        if not tokens(r["text"]):
            why["empty_text"] = why.get("empty_text", 0) + 1
            continue
        timed, info = aligners[r["lang"]].align(wav, words)
        if timed is None or info["score"] < min_score:
            reason = info.get("reason", "low_score")
            why[reason] = why.get(reason, 0) + 1
            continue
        scores.append(info["score"])
        interp += info["interpolated"]
        se = speech_end_ms(wav)
        eot = max(se, timed[-1][2]) + cfg.endpoint_delay_ms
        parts = oracle_from_words(timed, eot, cfg.partial_step_ms, pad_to(wav, eot))
        recs.append({"id": r["id"], "mode": "oracle", "asr": "none", "eot_ms": eot, "speech_end_ms": se,
                     "final_text": r["text"], "full_clip_text": r["text"], "partials": parts,
                     "word_times": [[w, a, b] for w, a, b in timed], "align_score": info["score"]})
    write_jsonl(out_path, recs)
    return {"turns": len(recs), "dropped": why, "words_interpolated": interp,
            "align_score_median": float(np.median(scores)) if scores else None,
            "aligners": {lg: a.model_id for lg, a in aligners.items()},
            "partials_per_turn": float(np.mean([len(x["partials"]) for x in recs])) if recs else 0}
