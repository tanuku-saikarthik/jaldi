"""Turn real datasets into one manifest: {id, lang, speaker, wav, text, split, dataset, task, duration_s}.

Adapters:
  hf          any Hugging Face audio dataset, columns chosen by name (presets for IndicVoices-Hindi)
  local       a folder of wavs + metadata.tsv (human-recorded mini test set, or any private data)
  spokenwoz   SpokenWOZ dialogue wavs + json: user turns from per-word timestamps (layout unverified;
              see `spokenwoz_turns`, the adapter tolerates the key names it has to guess)

Hard rule 2: splits are speaker-disjoint (hash of speaker id). Audio is written as 16 kHz mono wav;
`channel_8k=True` band-limits to telephone bandwidth so languages are compared on one channel.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from ..audio.assemble import SR, resample
from ..io import write_jsonl
from ..text import codemix_index, tokens
from .lexicon import DEVANAGARI_ENGLISH

PRESETS = {
    # IndicVoices Hindi. Columns as listed on the dataset card; gated (accept terms + HF token).
    "indicvoices-hi": {
        "dataset": "ai4bharat/IndicVoices", "config": "hindi", "split": "valid",
        "audio": "audio_filepath", "text": ["verbatim", "text", "normalized"],
        "speaker": "speaker_id", "task": "task_name", "duration": "duration", "lang": None,
    },
    "custom-hf": {},
}


def hinglish_share(text: str) -> float:
    """Share of tokens that are Latin-script or a known Devanagari-written English word."""
    toks = tokens(text)
    if not toks:
        return 0.0
    eng = sum(1 for t in toks if (t in DEVANAGARI_ENGLISH) or (t.isascii() and t.isalpha()))
    return eng / len(toks)


def tag_hindi_lang(text: str, threshold: float = 0.12) -> str:
    """'hinglish' when the transcript visibly mixes in English, else 'hi'. A heuristic, logged as such."""
    return "hinglish" if max(codemix_index(text), hinglish_share(text)) >= threshold else "hi"


def split_for(speaker: str, seed: int, test_frac: float = 0.25, val_frac: float = 0.10) -> str:
    h = int(hashlib.sha256(f"{seed}:{speaker}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def to_8k_channel(x: np.ndarray) -> np.ndarray:
    return resample(resample(x, SR, 8000), 8000, SR)


def _pick(row: dict, candidates, what: str):
    for c in ([candidates] if isinstance(candidates, str) else candidates):
        if c and c in row and row[c] not in (None, ""):
            return row[c]
    raise KeyError(f"no {what} column among {candidates}; this dataset has: {sorted(row)}")


def decode_audio(a) -> tuple[np.ndarray, int]:
    """HF audio cell (dict with bytes / path / array) -> mono float32, sample rate."""
    import soundfile as sf  # noqa: PLC0415

    if isinstance(a, dict) and a.get("array") is not None:
        x, sr = np.asarray(a["array"], np.float32), int(a["sampling_rate"])
    elif isinstance(a, dict) and a.get("bytes"):
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    else:
        x, sr = sf.read(a["path"] if isinstance(a, dict) else a, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float32), sr


def finalize(rows: list[dict], wav_dir: Path, audio: dict[str, tuple[np.ndarray, int]],
             channel_8k: bool, seed: int) -> list[dict]:
    import soundfile as sf  # noqa: PLC0415

    wav_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        x, sr = audio[r["id"]]
        x = resample(x, sr, SR)
        if channel_8k:
            x = to_8k_channel(x)
        peak = float(np.max(np.abs(x))) or 1.0
        x = (x / peak * 0.9).astype(np.float32)
        sf.write(wav_dir / f"{r['id']}.wav", x, SR)
        out.append({**r, "wav": f"{r['id']}.wav", "duration_s": round(len(x) / SR, 2),
                    "split": split_for(r["speaker"], seed), "channel_8k": channel_8k})
    return out


def prepare_hf(preset: str, out_dir: str, per_lang: int, seed: int = 13, min_s: float = 2.0,
               max_s: float = 15.0, tasks: list[str] | None = None, channel_8k: bool = True,
               scan_limit: int = 200_000, override: dict | None = None, lang: str | None = None) -> dict:
    """Stream a HF dataset, keep up to `per_lang` turns per language tag, spread over many speakers."""
    from datasets import Audio, load_dataset  # noqa: PLC0415

    spec = {**PRESETS.get(preset, {}), **(override or {})}
    if isinstance(spec.get("text"), str):
        spec["text"] = [spec["text"]]
    ds = load_dataset(spec["dataset"], spec.get("config"), split=spec["split"], streaming=True)
    ds = ds.cast_column(spec["audio"], Audio(decode=False))
    rng = random.Random(seed)
    per_speaker: Counter = Counter()
    kept: Counter = Counter()
    rows, audio = [], {}
    max_per_speaker = max(3, per_lang // 40)  # many speakers, none dominating
    for n, row in enumerate(ds):
        if n >= scan_limit or all(kept[k] >= per_lang for k in ([lang] if lang else ["hi", "hinglish"])):
            break
        task = str(row.get(spec.get("task") or "", "") or "")
        if tasks and task not in tasks:
            continue
        dur = float(row.get(spec.get("duration") or "", 0) or 0)
        if dur and not (min_s <= dur <= max_s):
            continue
        text = str(_pick(row, spec["text"], "transcript")).strip()
        if len(tokens(text)) < 3:
            continue
        tag = lang or spec.get("lang") or tag_hindi_lang(text)
        spk = str(_pick(row, spec["speaker"], "speaker"))
        if kept[tag] >= per_lang or per_speaker[(tag, spk)] >= max_per_speaker or rng.random() > 0.5:
            continue
        x, sr = decode_audio(row[spec["audio"]])
        if not (min_s <= len(x) / sr <= max_s):
            continue
        rid = f"{preset}-{n:07d}"
        rows.append({"id": rid, "lang": tag, "speaker": f"{preset}:{spk}", "text": text,
                     "dataset": preset, "task": task or "open"})
        audio[rid] = (x, sr)
        kept[tag] += 1
        per_speaker[(tag, spk)] += 1
    man = finalize(rows, Path(out_dir) / "wav", audio, channel_8k, seed)
    return _write_manifest(man, out_dir, {"preset": preset, "scanned_rows": n + 1, "tasks": tasks,
                                          "lang_tagging": "hi/hinglish by transcript heuristic"
                                          if not lang else f"fixed={lang}"})


def prepare_local(folder: str, out_dir: str, seed: int = 13, channel_8k: bool = False) -> dict:
    """folder/metadata.tsv with columns: file, text, lang (en|hi|hinglish), speaker. Wavs next to it."""
    import soundfile as sf  # noqa: PLC0415

    base = Path(folder)
    rows, audio = [], {}
    with (base / "metadata.tsv").open(encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            x, sr = sf.read(base / r["file"], dtype="float32")
            x = x.mean(axis=1) if x.ndim > 1 else x
            rid = f"local-{i:05d}"
            rows.append({"id": rid, "lang": r["lang"], "speaker": f"local:{r['speaker']}", "text": r["text"],
                         "dataset": "local", "task": r.get("task") or "open"})
            audio[rid] = (x, sr)
    man = finalize(rows, Path(out_dir) / "wav", audio, channel_8k, seed)
    return _write_manifest(man, out_dir, {"source": str(base)})


def spokenwoz_turns(dialogue: dict, user_channel: int | None = None, gap_ms: float = 700.0) -> list[dict]:
    """Split one SpokenWOZ dialogue json into user turns from per-word timestamps.

    UNVERIFIED layout: expects dialogue["log"][k]["words"] = [{word|text, begin_time, end_time,
    channel_id}, ...]. User turns are the words on `user_channel` (default: channel of the first turn);
    words are merged into one turn until a silence of gap_ms. Times are in seconds or milliseconds
    (detected from magnitude). Returns [{start_ms, end_ms, text, channel}].
    """
    words = []
    for turn in dialogue.get("log", []):
        for w in turn.get("words", []) or []:
            tx = w.get("word", w.get("text"))
            if tx is None or w.get("begin_time") is None:
                continue
            words.append((float(w["begin_time"]), float(w["end_time"]), str(tx), int(w.get("channel_id", 0))))
    if not words:
        return []
    scale = 1.0 if max(w[1] for w in words) > 3600 else 1000.0  # seconds -> ms
    words = [(b * scale, e * scale, t, c) for b, e, t, c in words]
    if user_channel is None:
        user_channel = words[0][3]
    words = sorted((w for w in words if w[3] == user_channel), key=lambda w: w[0])
    turns, cur = [], None
    for b, e, t, c in words:
        if cur and b - cur["end_ms"] <= gap_ms:
            cur["end_ms"] = max(cur["end_ms"], e)
            cur["text"] += " " + t
        else:
            cur = {"start_ms": b, "end_ms": e, "text": t, "channel": c}
            turns.append(cur)
    return turns


def prepare_spokenwoz(folder: str, out_dir: str, per_lang: int = 1500, seed: int = 13,
                      min_s: float = 2.0, max_s: float = 15.0, channel_8k: bool = True) -> dict:
    import soundfile as sf  # noqa: PLC0415

    base = Path(folder)
    jf = base / "data.json" if (base / "data.json").exists() else next(base.glob("*.json"))
    data = json.loads(jf.read_text(encoding="utf-8"))
    rows, audio = [], {}
    for did, dlg in data.items():
        wav_path = next(iter(list(base.rglob(f"{did}.wav"))), None)
        if wav_path is None:
            continue
        x, sr = sf.read(wav_path, dtype="float32")
        for k, t in enumerate(spokenwoz_turns(dlg)):
            dur = (t["end_ms"] - t["start_ms"]) / 1000
            if not (min_s <= dur <= max_s) or len(tokens(t["text"])) < 3:
                continue
            ch = x[:, t["channel"]] if x.ndim > 1 and t["channel"] < x.shape[1] else (x.mean(axis=1) if x.ndim > 1 else x)
            seg = ch[int(t["start_ms"] / 1000 * sr): int(t["end_ms"] / 1000 * sr)]
            rid = f"spokenwoz-{did}-{k:03d}"
            rows.append({"id": rid, "lang": "en", "speaker": f"spokenwoz:{did}:{t['channel']}",
                         "text": t["text"], "dataset": "spokenwoz", "task": "booking"})
            audio[rid] = (seg.astype(np.float32), sr)
            if len(rows) >= per_lang:
                break
        if len(rows) >= per_lang:
            break
    man = finalize(rows, Path(out_dir) / "wav", audio, channel_8k, seed)
    return _write_manifest(man, out_dir, {"source": str(base), "layout": "unverified"})


def _write_manifest(rows: list[dict], out_dir: str, extra: dict) -> dict:
    write_jsonl(Path(out_dir) / "manifest.jsonl", rows)
    by = Counter((r["lang"], r["split"]) for r in rows)
    meta = {**extra, "n": len(rows), "by_lang_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())},
            "speakers": len({r["speaker"] for r in rows}),
            "hours": round(sum(r["duration_s"] for r in rows) / 3600, 3)}
    (Path(out_dir) / "manifest_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta
