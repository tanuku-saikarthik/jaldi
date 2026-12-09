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
import re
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
        "dataset": "ai4bharat/IndicVoices", "config": "hindi", "split": ["valid", "train"],  # valid first
        "audio": "audio_filepath", "text": ["normalized", "text", "verbatim"],  # standard spelling (checked 2026-12-09)
        "speaker": "speaker_id", "task": "task_name", "duration": "duration",
        # Spontaneous role-play conversations only (closest to SpokenWOZ's role-play calls). The pilot showed the
        # "Commands"/"Shopping" tasks are read-out scripts with mismatched labels, so they are excluded.
        "tasks": ["Conversation"],
        # One language bucket. The transcript heuristic tagged mostly "ok / thank you" fillers as Hinglish, so
        # code-mixing is kept as a per-turn score ("codemix") for analysis instead of a separate bucket.
        "lang": "hi",
        "drop_if": ["<unintelligible>"],  # the reference itself is uncertain there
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


_TAG = re.compile(r"<[^<>]*>")


def clean_transcript(text: str) -> str:
    """Drop annotation tags such as <noise>, <breathing>, <uhh> and collapse spaces."""
    return " ".join(_TAG.sub(" ", text or "").split())


def codemix_score(text: str) -> float:
    return round(max(codemix_index(text), hinglish_share(text)), 3)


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
    splits = spec["split"] if isinstance(spec["split"], list) else [spec["split"]]
    try:
        parts = [load_dataset(spec["dataset"], spec.get("config"), split=sp, streaming=True) for sp in splits]
    except Exception as e:  # noqa: BLE001
        if "gated" in str(e).lower():
            raise SystemExit(
                f"{spec['dataset']} is gated for this Hugging Face account. Open "
                f"https://huggingface.co/datasets/{spec['dataset']} while logged in as the owner of HF_TOKEN, "
                "accept the terms (or wait for approval), then re-run. Fine-grained tokens must allow "
                "'public gated repos you can access'.") from e
        raise
    import itertools  # noqa: PLC0415

    ds = itertools.chain.from_iterable(d.cast_column(spec["audio"], Audio(decode=False)) for d in parts)
    rng = random.Random(seed)
    per_speaker: Counter = Counter()
    kept: Counter = Counter()
    rows, audio = [], {}
    max_per_speaker = max(3, per_lang // 40)  # many speakers, none dominating
    tasks = tasks or spec.get("tasks")
    primary = lang or spec.get("lang") or spec.get("primary_lang")
    for n, row in enumerate(ds):
        full = [primary] if primary else ["hi", "hinglish"]
        if n >= scan_limit or all(kept[k] >= per_lang for k in full):
            break
        if n % 2000 == 0:
            print(f"[prepare] scanned {n} rows, kept {dict(kept)}", flush=True)
        task = str(row.get(spec.get("task") or "", "") or "")
        if tasks and not any(t.lower() in task.lower() for t in tasks):
            continue
        dur = float(row.get(spec.get("duration") or "", 0) or 0)
        if dur and not (min_s <= dur <= max_s):
            continue
        raw = str(_pick(row, spec["text"], "transcript"))
        if any(d in raw for d in spec.get("drop_if", [])):
            continue
        text = clean_transcript(raw)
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
                     "dataset": preset, "task": task or "open", "codemix": codemix_score(text)})
        audio[rid] = (x, sr)
        kept[tag] += 1
        per_speaker[(tag, spk)] += 1
    man = finalize(rows, Path(out_dir) / "wav", audio, channel_8k, seed)
    return _write_manifest(man, out_dir, {"preset": preset, "scanned_rows": n + 1, "tasks": tasks,
                                          "by_task": dict(Counter(r["task"] for r in man)),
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


def _num(v) -> float | None:
    """Seconds/ms as float, numeric string, or 'HH:MM:SS.mmm' / 'MM:SS.mmm'. None if unparsable."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        pass
    try:
        parts = [float(x) for x in str(v).split(":")]
    except ValueError:
        return None
    sec = 0.0
    for x in parts:
        sec = sec * 60 + x
    return sec


def _log_turns(dialogue: dict) -> list[dict]:
    """dialogue["log"] as an ordered list of turns. The dataset card shows it keyed by turn id."""
    log = dialogue.get("log", [])
    if isinstance(log, dict):
        return [v for _, v in sorted(log.items(), key=lambda kv: (int(kv[0]) if str(kv[0]).isdigit() else 1e9,
                                                                  str(kv[0])))]
    return list(log)


def describe_dialogue(dlg) -> str:
    """Compact structural dump of one annotation entry, for debugging unknown layouts."""
    def short(v, n=160):
        t = repr(v)
        return t if len(t) <= n else t[:n] + "..."
    if not isinstance(dlg, dict):
        return f"entry is {type(dlg).__name__}: {short(dlg)}"
    out = [f"top-level keys: {list(dlg)[:20]}"]
    log = dlg.get("log")
    out.append(f"log type: {type(log).__name__}, len={len(log) if log is not None else None}")
    turns = _log_turns(dlg) if log is not None else []
    for i, t in enumerate(turns[:2]):
        if isinstance(t, dict):
            out.append(f"log[{i}] keys: {list(t)[:20]}")
            ws = t.get("words")
            out.append(f"log[{i}].words type: {type(ws).__name__}, len={len(ws) if ws is not None else None}")
            if ws:
                out.append(f"log[{i}].words[0]: {short(ws[0])}")
            for k in ("text", "metadata", "turn_id", "speaker"):
                if k in t:
                    out.append(f"log[{i}][{k!r}]: {short(t[k])}")
        else:
            out.append(f"log[{i}] is {type(t).__name__}: {short(t)}")
    return "\n".join("[spokenwoz][debug] " + ln for ln in out)


def _wget(w: dict, *names: str):
    """Value of the first present key, ignoring case and underscores ('BeginTime' == 'begin_time')."""
    flat = {str(k).lower().replace("_", ""): v for k, v in w.items()}
    for n in names:
        v = flat.get(n)
        if v not in (None, ""):
            return v
    return None


def _dialogue_words(dialogue: dict) -> list[tuple]:
    """All words as (turn_index, begin_ms, end_ms, text, channel_id). Seconds vs ms detected from magnitude."""
    words = []
    for i, turn in enumerate(_log_turns(dialogue)):
        for w in turn.get("words", []) or []:
            tx = _wget(w, "word", "text", "wordcontext", "content")
            bt, et = _num(_wget(w, "begintime")), _num(_wget(w, "endtime"))
            if tx is None or bt is None or et is None:
                continue
            ch = int(float(_wget(w, "channelid") or 0))
            words.append((i, bt, et, str(tx), ch))
    if not words:
        return []
    scale = 1.0 if max(w[2] for w in words) > 3600 else 1000.0  # seconds -> ms
    return [(i, b * scale, e * scale, t, c) for i, b, e, t, c in words]


def spokenwoz_turns(dialogue: dict, gap_ms: float = 700.0, parity: int = 0) -> list[dict]:
    """Split one SpokenWOZ dialogue json into the user's turns from per-word timestamps.

    Real layout (checked on MUL0003): log is a list; log[i]["words"] = [{Word, BeginTime, EndTime (ms),
    ChannelId, Word_index}]. ChannelId is NOT reliable for speaker identity (turns 0 and 1 both showed 0),
    so the speaker is the turn parity: even log turns are the user (MultiWOZ convention, the user speaks
    first; confirmed on MUL0003: log[0] = "hello is this customer service center"). parity=1 gives the agent.
    Words of those turns are merged until a silence of gap_ms. Returns [{start_ms, end_ms, text, channel}]
    where channel is the majority ChannelId (only a fallback; the audio channel is picked by energy).
    """
    turns, cur, votes = [], None, {}
    for _i, b, e, t, c in sorted((w for w in _dialogue_words(dialogue) if w[0] % 2 == parity),
                                key=lambda w: w[1]):
        votes[c] = votes.get(c, 0) + 1
        if cur and b - cur["end_ms"] <= gap_ms:
            cur["end_ms"] = max(cur["end_ms"], e)
            cur["text"] += " " + t
        else:
            cur = {"start_ms": b, "end_ms": e, "text": t, "channel": c}
            turns.append(cur)
    top = max(votes, key=votes.get) if votes else 0
    for t in turns:
        t["channel"] = top
    return turns


def decode_audio_multi(a) -> tuple[np.ndarray, int]:
    """Audio cell -> float32 array (n,) or (n, channels), sample rate. Keeps channels (SpokenWOZ is 2-ch).

    Accepts HF cells decoded with decode=False ({"bytes"|"path"}), {"array","sampling_rate"}, or a
    torchcodec AudioDecoder (what `datasets` returns by default for this mirror).
    """
    import soundfile as sf  # noqa: PLC0415

    if hasattr(a, "get_all_samples"):  # torchcodec AudioDecoder
        smp = a.get_all_samples()
        return np.asarray(smp.data, np.float32).T, int(smp.sample_rate)
    if isinstance(a, dict) and a.get("array") is not None:
        x = np.asarray(a["array"], np.float32)
        return (x.T if x.ndim > 1 and x.shape[0] < x.shape[1] else x), int(a["sampling_rate"])
    if isinstance(a, dict) and a.get("bytes"):
        return sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
    return sf.read(a["path"] if isinstance(a, dict) else a, dtype="float32")


def _rms(seg: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(seg)))) if len(seg) else 0.0


def pick_user_channel(x: np.ndarray, sr: int, user: list[dict], agent: list[dict], fallback: int = 0) -> int:
    """Audio channel that is louder during user speech than during agent speech (stereo, one speaker per channel)."""
    if x.ndim == 1 or x.shape[1] < 2 or not user:
        return 0 if x.ndim == 1 else min(fallback, x.shape[1] - 1)

    def spans(ts):
        return [(int(t["start_ms"] / 1000 * sr), int(t["end_ms"] / 1000 * sr)) for t in ts]

    score = []
    for ch in range(x.shape[1]):
        u = np.mean([_rms(x[a:b, ch]) for a, b in spans(user)])
        g = np.mean([_rms(x[a:b, ch]) for a, b in spans(agent)]) if agent else 0.0
        score.append(u - g)
    return int(np.argmax(score))


def cut_spokenwoz_turns(did: str, dlg: dict, x: np.ndarray, sr: int, min_s: float, max_s: float):
    """User turns of one dialogue -> (manifest rows, {id: (audio, sr)}). Cuts the user's own channel."""
    rows, audio = [], {}
    user = spokenwoz_turns(dlg)
    uch = pick_user_channel(x, sr, user, spokenwoz_turns(dlg, parity=1), user[0]["channel"] if user else 0)
    for k, t in enumerate(user):
        dur = (t["end_ms"] - t["start_ms"]) / 1000
        if not (min_s <= dur <= max_s) or len(tokens(t["text"])) < 3:
            continue
        ch = x[:, uch] if x.ndim > 1 else x
        seg = ch[int(t["start_ms"] / 1000 * sr): int(t["end_ms"] / 1000 * sr)]
        rid = f"spokenwoz-{did}-{k:03d}"
        rows.append({"id": rid, "lang": "en", "speaker": f"spokenwoz:{did}:{uch}",
                     "text": t["text"], "dataset": "spokenwoz", "task": "booking"})
        audio[rid] = (seg.astype(np.float32), sr)
    return rows, audio


def load_spokenwoz_annotations(path: str) -> dict:
    """Official Text Training & Dev JSON: {dialogue_id: dialogue}. Accepts a file or a folder holding it."""
    if str(path).startswith("hf:"):  # e.g. hf:ssz1111/SpokenWOZ-Train-Text -> its data.json (~246 MB)
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        print(f"[spokenwoz] downloading annotations {str(path)[3:]}/data.json (~246 MB, cached after first run)", flush=True)
        path = hf_hub_download(str(path)[3:], "data.json", repo_type="dataset")
        print(f"[spokenwoz] annotations downloaded: {path}", flush=True)
    p = Path(path)
    jf = p if p.is_file() else (p / "data.json" if (p / "data.json").exists() else next(p.glob("*.json")))
    print("[spokenwoz] parsing annotation JSON (can take 1-3 min, uses a few GB RAM)", flush=True)
    data = json.loads(jf.read_text(encoding="utf-8"))
    print(f"[spokenwoz] annotations ready: {len(data)} entries", flush=True)
    if isinstance(data, list):  # tolerate [{"dialogue_id"|"id": ..., ...}]
        data = {d.get("dialogue_id", d.get("id")): d for d in data}
    return data


def prepare_spokenwoz_rows(rows_iter, ann: dict, out_dir: str, per_lang: int = 1500, seed: int = 13,
                           min_s: float = 2.0, max_s: float = 15.0, channel_8k: bool = True,
                           audio_col: str = "wav", key_col: str = "__key__",
                           extra: dict | None = None) -> dict:
    """Join dialogue audio rows (key = '<dir>/<dialogue id>') with the official annotations by id."""
    rows, audio, seen, no_ann = [], {}, set(), 0
    print("[spokenwoz] streaming dialogue audio (first shard can take a few minutes)", flush=True)
    for r in rows_iter:
        did = str(r[key_col]).split("/")[-1].removesuffix(".wav")
        if did in seen:
            continue
        seen.add(did)
        if did not in ann:
            no_ann += 1
            continue
        x, sr = decode_audio_multi(r[audio_col])
        rr, aa = cut_spokenwoz_turns(did, ann[did], x, sr, min_s, max_s)
        if len(seen) == 1:
            print(f"[spokenwoz][debug] first dialogue {did}: audio shape={getattr(x, 'shape', None)} sr={sr}; "
                  f"user turns found={len(spokenwoz_turns(ann[did]))}, kept={len(rr)}", flush=True)
        if len(seen) == 3 and not rows:
            print(describe_dialogue(ann[did]), flush=True)
        if len(seen) >= 30 and not rows:
            raise SystemExit("[spokenwoz] 30 dialogues, 0 usable turns: annotation layout differs from the parser. "
                             "Paste the [spokenwoz][debug] lines above to the developer.")
        keep = rr[: max(0, per_lang - len(rows))]
        rows += keep
        audio.update({q["id"]: aa[q["id"]] for q in keep})
        if len(seen) % 5 == 0 or len(rows) >= per_lang:
            print(f"[spokenwoz] dialogues={len(seen)} turns={len(rows)}/{per_lang} no_annotation={no_ann}", flush=True)
        if len(rows) >= per_lang:
            break
    man = finalize(rows, Path(out_dir) / "wav", audio, channel_8k, seed)
    return _write_manifest(man, out_dir, {**(extra or {}), "dialogues_seen": len(seen),
                                          "dialogues_without_annotation": no_ann, "layout": "log[i].words: Word/BeginTime/EndTime(ms); user = even turns"})


DEFAULT_ANN = "hf:ssz1111/SpokenWOZ-Train-Text"


def prepare_spokenwoz_hf(ann_path: str, out_dir: str, per_lang: int = 1500, seed: int = 13,
                         dataset: str = "ssz1111/SpokenWOZ-Train-Audio", splits=("train", "validation"),
                         **kw) -> dict:
    """Stream whole-dialogue audio from the HF mirror, annotations from the official text JSON.

    The mirror has columns `wav` (AudioDecoder) and `__key__` only: no transcript, timestamps or channels.
    """
    from datasets import load_dataset  # noqa: PLC0415

    ann = load_spokenwoz_annotations(ann_path)

    def stream():
        for sp in splits:
            yield from load_dataset(dataset, split=sp, streaming=True)

    return prepare_spokenwoz_rows(stream(), ann, out_dir, per_lang, seed,
                                  extra={"source": dataset, "annotations": str(ann_path)}, **kw)


def prepare_spokenwoz(folder: str, out_dir: str, per_lang: int = 1500, seed: int = 13,
                      min_s: float = 2.0, max_s: float = 15.0, channel_8k: bool = True) -> dict:
    """Local folder with <dialogue id>.wav files + the official JSON."""
    import soundfile as sf  # noqa: PLC0415

    base = Path(folder)
    ann = load_spokenwoz_annotations(folder)
    wavs = {w.stem: w for w in base.rglob("*.wav")}

    def rows_iter():
        for did, w in wavs.items():
            x, sr = sf.read(w, dtype="float32")
            yield {"__key__": did, "wav": {"array": x, "sampling_rate": sr}}

    return prepare_spokenwoz_rows(rows_iter(), ann, out_dir, per_lang, seed, min_s, max_s, channel_8k,
                                  extra={"source": str(base)})


def _write_manifest(rows: list[dict], out_dir: str, extra: dict) -> dict:
    write_jsonl(Path(out_dir) / "manifest.jsonl", rows)
    by = Counter((r["lang"], r["split"]) for r in rows)
    meta = {**extra, "n": len(rows), "by_lang_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())},
            "speakers": len({r["speaker"] for r in rows}),
            "hours": round(sum(r["duration_s"] for r in rows) / 3600, 3)}
    (Path(out_dir) / "manifest_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta
