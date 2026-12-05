"""Real-speech track: CPU tests with a fake ASR and synthetic audio. No GPU, no network, no datasets."""

import csv
import json

import numpy as np
import soundfile as sf

from jaldi.asr import real_partials as RP
from jaldi.audio.prosody import FRAME_MS, vad
from jaldi.config import Config
from jaldi.eval.real_m1 import export_audit, gap_ci, late_flip, real_m1, score_audit
from jaldi.io import read_jsonl
from jaldi.labels.real_judge import (
    Judgement,
    LexicalJudge,
    build_real_labels,
    judge_turns,
    parse_judgement,
)
from jaldi.real import sources as S

SR = 16000
SENT = {
    "en": "i want to cancel my booking but only if it is a window seat",
    "hi": "mujhe kal ki booking cancel nahi karni",
    "hinglish": "please book the table for four people no for six people",
}


def _tone(sec: float) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


class FakeASR:
    """Reveals 2.5 words per second of speech found in the audio it is given (prefix-causal)."""

    sentence = ""

    def __init__(self, *_, **__):
        pass

    def __call__(self, wavs, lang):
        out = []
        for w in wavs:
            sp_s = vad(w, SR).sum() * FRAME_MS / 1000
            words = type(self).sentence.split()
            n = min(len(words), int(sp_s * 2.5))
            out.append((" ".join(words[:n]), 0.9))
        return out


def _make_local(tmp_path, n_per_lang=6):
    folder = tmp_path / "rec"
    folder.mkdir()
    rows = []
    for lang, sent in SENT.items():
        for i in range(n_per_lang):
            name = f"{lang}{i}.wav"
            sf.write(folder / name, np.concatenate([np.zeros(SR // 5, np.float32), _tone(len(sent.split()) / 2.5 + 0.2)]), SR)
            rows.append({"file": name, "text": sent, "lang": lang, "speaker": f"{lang}-s{i}"})
    with (folder / "metadata.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "text", "lang", "speaker"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return folder


def test_split_is_speaker_disjoint_and_deterministic():
    spk = [f"s{i}" for i in range(400)]
    sp = {s: S.split_for(s, 13) for s in spk}
    assert sp == {s: S.split_for(s, 13) for s in spk}
    assert {"train", "val", "test"} == set(sp.values())
    assert 0.15 < np.mean([v == "test" for v in sp.values()]) < 0.35


def test_language_tagging():
    assert S.tag_hindi_lang("मुझे कल की बुकिंग कैंसल नहीं करनी") == "hinglish"
    assert S.tag_hindi_lang("आज मौसम बहुत अच्छा है और हम घूमने जाएंगे") == "hi"
    assert S.tag_hindi_lang("mujhe order cancel karna hai") == "hinglish"


def test_spokenwoz_turns_from_word_times():
    dlg = {"log": [
        {"words": [{"word": "i", "begin_time": 0.0, "end_time": 0.2, "channel_id": 0},
                   {"word": "need", "begin_time": 0.25, "end_time": 0.5, "channel_id": 0},
                   {"word": "a", "begin_time": 2.0, "end_time": 2.1, "channel_id": 0},
                   {"word": "table", "begin_time": 2.15, "end_time": 2.6, "channel_id": 0}]},
        {"words": [{"word": "sure", "begin_time": 1.0, "end_time": 1.4, "channel_id": 1}]},
    ]}
    t = S.spokenwoz_turns(dlg)
    assert [x["text"] for x in t] == ["i need", "a table"]
    assert t[0]["start_ms"] == 0 and t[1]["end_ms"] == 2600


def test_parse_judgement():
    assert parse_judgement('ok {"complete": true, "relation": "conflict"}') == Judgement(True, "conflict")
    assert parse_judgement('{"complete": "yes", "relation": "same"}') is None
    assert parse_judgement("nonsense") is None


def test_lexical_judge_cases():
    j = LexicalJudge()
    assert j("mujhe kal ki booking cancel", SENT["hi"]).relation == "conflict"
    assert j("book a table for four", "book a table for four at eight").relation == "less"
    assert j("send it to tuesday", "send it to tuesday no wednesday").relation == "conflict"
    assert j("where is my order", "where is my order please").relation == "same"


def test_identical_text_is_not_sent_to_the_judge():
    calls = []

    class Spy:
        def __call__(self, p, f):
            calls.append((p, f))
            return Judgement(True, "less")

    turns = [{"final_text": "a b c", "partials": [{"text": "a b"}, {"text": "a b c"}, {"text": "a b"}]}]
    res = judge_turns(turns, Spy())
    assert calls == [("a b", "a b c")]
    assert res[("a b c", "a b c")].relation == "same"


def test_partials_are_causal_wrt_future_audio():
    FakeASR.sentence = SENT["en"]
    cfg = Config()
    wav = np.concatenate([_tone(2.5), np.zeros(SR // 2, np.float32)])
    p_full, *_ = RP.turn_partials(wav, FakeASR(), "en", None, cfg)
    cut = 1.4
    noisy = wav.copy()
    noisy[int(cut * SR):] = np.random.default_rng(0).normal(0, 0.3, len(noisy) - int(cut * SR))
    p_noisy, *_ = RP.turn_partials(noisy, FakeASR(), "en", None, cfg)
    early_full = [(p["t_ms"], p["text"]) for p in p_full if p["t_ms"] <= cut * 1000]
    early_noisy = [(p["t_ms"], p["text"]) for p in p_noisy if p["t_ms"] <= cut * 1000]
    assert early_full and early_full == early_noisy


def test_end_to_end_real_track_on_cpu(tmp_path, monkeypatch):
    folder = _make_local(tmp_path)
    data = tmp_path / "data"
    meta = S.prepare_local(str(folder), str(data), seed=13)
    assert meta["n"] == 18 and meta["speakers"] == 18

    class PerLang(FakeASR):
        def __call__(self, wavs, lang):
            FakeASR.sentence = SENT[{"en": "en", "hi": "hi"}.get(lang, "hinglish")]
            return super().__call__(wavs, lang)

    monkeypatch.setattr(RP, "WhisperASR", PerLang)
    cfg = Config(data_dir=str(data), results_dir=str(tmp_path / "res"))
    # hinglish clips are asked for as "hi" by WHISPER_LANG; give them their own sentence through the id
    rep = RP.real_partials(str(data / "manifest.jsonl"), str(data / "wav"), str(data / "partials.jsonl"), cfg,
                           {"en": "whisper", "hi": "whisper", "hinglish": "whisper"}, use_turn_detector=False)
    assert rep["turns"] == 18
    recs = read_jsonl(data / "partials.jsonl")
    assert all(r["partials"][-1]["t_ms"] == r["eot_ms"] for r in recs)
    assert all(r["eot_ms"] - r["speech_end_ms"] == cfg.endpoint_delay_ms for r in recs)

    lab = build_real_labels(str(data / "manifest.jsonl"), str(data / "partials.jsonl"),
                            str(data / "labels.jsonl"), LexicalJudge(), max_wer=10.0)
    turns = read_jsonl(data / "labels.jsonl")
    assert lab["n_turns"] == len(turns) > 0
    for t in turns:
        assert t["partials"][-1]["l2"] == 1 and t["partials"][-1]["l1"] == 1
        assert t["final_action"] == {"meaning": "FINAL"}
    m1 = real_m1(turns, cfg)
    assert set(m1["by_lang"]) <= {"en", "hi", "hinglish"}
    json.dumps(m1)


def test_late_flip_and_gap():
    t = {"final_text": "a b c d", "partials": [
        {"text": "a b c", "actionable": 1, "contradicts": 1},
        {"text": "a b", "actionable": 0, "contradicts": 1}]}
    assert late_flip(t, 1) and late_flip(t, 2)
    t["partials"][0]["text"] = "a"
    assert not late_flip(t, 2)
    d, lo, hi = gap_ci([1.0] * 80 + [0.0] * 20, [1.0] * 20 + [0.0] * 80, n=200)
    assert lo > 0.3 and abs(d - 0.6) < 1e-9 and hi > d


def test_audit_roundtrip(tmp_path):
    turns = []
    for lang in ("en", "hi", "hinglish"):
        for i in range(12):
            rel = ("conflict", "same", "less")[i % 3]
            turns.append({"id": f"{lang}{i}", "lang": lang, "final_text": "x y z w",
                          "partials": [{"text": "x y", "actionable": 1, "relation": rel}]})
    lp = tmp_path / "labels.jsonl"
    lp.write_text("\n".join(json.dumps(t) for t in turns))
    out = tmp_path / "audit.csv"
    assert export_audit(str(lp), str(out), n_per_lang=9) == 27
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    for r in rows:
        r["human_relation"] = r["judge_relation"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = score_audit(str(out))
    assert s["accuracy"] == 1.0 and s["kappa"] == 1.0 and s["conflict_recall"] == 1.0
