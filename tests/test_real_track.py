"""Real-speech track: CPU tests with a fake ASR and synthetic audio. No GPU, no network, no datasets."""

import csv
import json
import sys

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
    assert parse_judgement('ok {"complete": true, "relation": "conflict"}') == Judgement(True, "conflict", "other")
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


def test_audit_is_blind_and_scores_weighted(tmp_path):
    turns = []
    for lang in ("en", "hi", "hinglish"):
        for i in range(30):
            rel = ("conflict", "same", "less", "less", "less", "same")[i % 6]  # conflict is the rare stratum
            turns.append({"id": f"{lang}{i}", "lang": lang, "final_text": "x y z w",
                          "partials": [{"text": f"x y {i}", "actionable": 1, "relation": rel}]})
    lp = tmp_path / "labels.jsonl"
    lp.write_text("\n".join(json.dumps(t) for t in turns))
    out = tmp_path / "audit.csv"
    assert export_audit(str(lp), str(out), n_per_lang=9) == 27
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert not any("judge" in c for c in rows[0])  # annotators never see the judge
    key = json.loads((tmp_path / "audit.csv.key.json").read_text())
    assert key["strata_sizes"]["en/less"] == 15 and key["strata_sizes"]["en/conflict"] == 5
    for r in rows:  # human agrees with the judge everywhere; a second annotator on 6 rows
        r["human_relation"] = key["items"][r["item"]]["judge_relation"]
    for r in rows[:6]:
        r["human2_relation"] = r["human_relation"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = score_audit(str(out))
    assert s["all"]["accuracy_weighted"] == 1.0 and s["all"]["conflict_recall_weighted"] == 1.0
    assert abs(s["all"]["human_conflict_rate_weighted"] - 1 / 6) < 1e-9  # population rate, not sample rate
    assert s["human_human"]["n"] == 6 and s["human_human"]["agreement"] == 1.0


def _stereo_wav_bytes(sec_user=(0.0, 1.2), sec_agent=(1.4, 2.0), total=3.0):
    import io

    n = int(total * SR)
    x = np.zeros((n, 2), np.float32)
    for ch, (a, b) in enumerate((sec_user, sec_agent)):
        t = np.arange(int((b - a) * SR)) / SR
        x[int(a * SR): int(a * SR) + len(t), ch] = 0.4 * np.sin(2 * np.pi * (180 + 60 * ch) * t)
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV")
    return buf.getvalue()


def _dialogue():
    w = lambda tx, b, e, ch: {"word": tx, "begin_time": b, "end_time": e, "channel_id": ch}  # noqa: E731
    return {"log": [
        {"words": [w("i", 0.0, 0.2, 0), w("need", 0.25, 0.5, 0), w("a", 0.55, 0.7, 0), w("table", 0.75, 1.2, 0)]},
        {"words": [w("sure", 1.4, 2.0, 1)]},
    ]}


def test_spokenwoz_hf_adapter_joins_audio_rows_with_annotations(tmp_path):
    class FakeDecoder:  # what datasets returns by default for the HF mirror
        def get_all_samples(self):
            x, sr = sf.read(__import__("io").BytesIO(_stereo_wav_bytes()), dtype="float32")

            class S_:
                data, sample_rate = x.T, sr

            return S_

    rows = [
        {"__key__": "audio_5700_train_dev/MUL0003", "wav": FakeDecoder()},
        {"__key__": "audio_5700_train_dev/MUL0003", "wav": FakeDecoder()},  # duplicate row is ignored
        {"__key__": "audio_5700_train_dev/NOANN", "wav": {"bytes": _stereo_wav_bytes()}},
        {"__key__": "audio_5700_train_dev/PMUL9", "wav": {"bytes": _stereo_wav_bytes()}},
    ]
    ann = {"MUL0003": _dialogue(), "PMUL9": _dialogue()}
    meta = S.prepare_spokenwoz_rows(iter(rows), ann, str(tmp_path / "d"), per_lang=10, min_s=0.5)
    assert meta["n"] == 2 and meta["dialogues_seen"] == 3 and meta["dialogues_without_annotation"] == 1
    man = read_jsonl(tmp_path / "d" / "manifest.jsonl")
    assert {m["text"] for m in man} == {"i need a table"} and all(m["lang"] == "en" for m in man)
    x, sr = sf.read(tmp_path / "d" / "wav" / man[0]["wav"])
    assert sr == SR and 1.0 < len(x) / SR < 1.4
    assert float(np.abs(x).max()) > 0.5  # the user's channel was cut, not the silent agent channel
    # same dialogue never lands in two splits
    assert len({m["split"] for m in man if m["speaker"] == man[0]["speaker"]}) == 1


def test_spokenwoz_annotation_loader_accepts_dict_list_and_folder(tmp_path):
    (tmp_path / "data.json").write_text(json.dumps({"MUL0001": _dialogue()}))
    assert "MUL0001" in S.load_spokenwoz_annotations(str(tmp_path))
    f = tmp_path / "l.json"
    f.write_text(json.dumps([{"dialogue_id": "MUL0002", **_dialogue()}]))
    assert "MUL0002" in S.load_spokenwoz_annotations(str(f))


def test_spokenwoz_log_keyed_by_turn_id_with_string_times():
    dlg = {"log": {
        "1": {"words": [{"word": "sure", "begin_time": "1.4", "end_time": "2.0", "channel_id": "1"}]},
        "0": {"words": [{"word": "i", "begin_time": "0.0", "end_time": "0.2", "channel_id": "0"},
                        {"word": "need", "begin_time": "0.25", "end_time": "0.5", "channel_id": "0"},
                        {"word": "a", "begin_time": "0.55", "end_time": "0.7", "channel_id": "0"},
                        {"word": "table", "begin_time": "0.75", "end_time": "1.2", "channel_id": "0"}]},
        "2": {"words": [{"text": "for", "begin_time": "00:03.0", "end_time": "00:03.2", "channel_id": 0},
                        {"text": "six", "begin_time": "00:03.25", "end_time": "00:03.6", "channel_id": 0}]},
    }}
    t = S.spokenwoz_turns(dlg)
    assert [x["text"] for x in t] == ["i need a table", "for six"] and t[1]["start_ms"] == 3000
    assert all(x["channel"] == 0 for x in t)  # even turns vote channel 0 as the user, even if system spoke on 1


def test_hf_spec_downloads_data_json(tmp_path, monkeypatch):
    f = tmp_path / "data.json"
    f.write_text(json.dumps({"MUL0001": _dialogue()}))
    import sys
    import types

    huggingface_hub = types.ModuleType("huggingface_hub")
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    seen = {}

    def fake(repo, name, repo_type=None, **kw):
        seen.update(repo=repo, name=name, repo_type=repo_type)
        return str(f)

    huggingface_hub.hf_hub_download = fake
    ann = S.load_spokenwoz_annotations(S.DEFAULT_ANN)
    assert "MUL0001" in ann and seen == {"repo": "ssz1111/SpokenWOZ-Train-Text", "name": "data.json",
                                         "repo_type": "dataset"}


def test_spokenwoz_real_layout_capitalised_keys_ms_and_unreliable_channel_id():
    """Layout seen on MUL0003: Word/BeginTime/EndTime in ms, ChannelId 0 on both speakers' first words."""
    def w(word, b, e):
        return {"Word": word, "BeginTime": b, "EndTime": e, "ChannelId": 0, "Word_index": 0}

    dlg = {"goal": {}, "log": [
        {"text": "i need a table", "words": [w("i", 240, 400), w("need", 420, 700), w("a", 720, 800),
                                              w("table", 820, 1300)]},
        {"text": "sure", "words": [w("sure", 2780, 3300), w("thing", 3320, 3700)]},
    ]}
    t = S.spokenwoz_turns(dlg)
    assert [x["text"] for x in t] == ["i need a table"] and t[0]["start_ms"] == 240 and t[0]["end_ms"] == 1300
    assert [x["text"] for x in S.spokenwoz_turns(dlg, parity=1)] == ["sure thing"]
    sr = 8000
    x = np.zeros((sr * 5, 2), np.float32)
    x[int(0.24 * sr):int(1.3 * sr), 1] = 0.5   # user speaks on audio channel 1
    x[int(2.78 * sr):int(3.7 * sr), 0] = 0.5   # agent on channel 0
    rows, audio = S.cut_spokenwoz_turns("MUL0003", dlg, x, sr, min_s=0.5, max_s=15.0)
    assert len(rows) == 1 and rows[0]["speaker"] == "spokenwoz:MUL0003:1"
    assert float(np.abs(audio[rows[0]["id"]][0]).max()) > 0.4


def test_openai_judge_caches_replies_and_records_model(tmp_path, monkeypatch):
    import types

    calls = []

    class _Completions:
        def create(self, model, messages, **kw):
            calls.append(messages[-1]["content"])
            assert kw["response_format"] == {"type": "json_object"} and "max_tokens" not in kw
            rel = "conflict" if 'PARTIAL: "booking cancel"' in messages[-1]["content"] else "less"
            msg = types.SimpleNamespace(content=f'{{"complete": true, "relation": "{rel}"}}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model + "-2026",
                                         system_fingerprint="fp_x")

    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    from jaldi.labels.real_judge import OpenAIJudge

    cache = tmp_path / "cache.jsonl"
    pairs = [("booking cancel", "booking cancel nahi karni"), ("book a table", "book a table for two")]
    j = OpenAIJudge("gpt-x", str(cache), workers=2)
    assert [x.relation for x in j.batch(pairs)] == ["conflict", "less"] and len(calls) == 2
    assert j.served_models["gpt-x-2026"] == 2
    j2 = OpenAIJudge("gpt-x", str(cache), workers=2)  # re-run: everything from the cache, no new calls
    assert [x.relation for x in j2.batch(pairs)] == ["conflict", "less"] and len(calls) == 2


def test_counting_judge_dry_run():
    from jaldi.labels.real_judge import CountingJudge, judge_turns

    turns = [{"final_text": "a b c", "partials": [{"text": "a"}, {"text": "a b"}, {"text": "a b"}, {"text": "a b c"}]}]
    cj = CountingJudge()
    judge_turns(turns, cj)
    assert cj.n_calls == 2 and cj.prompt_chars > 0  # duplicates and the identical final are not sent


def test_openai_judge_drops_parameters_the_model_rejects(tmp_path, monkeypatch):
    import types

    class BadRequestError(Exception):
        pass

    seen = []

    class _Completions:
        def create(self, model, messages, **kw):
            seen.append(sorted(kw))
            if "temperature" in kw:
                raise BadRequestError("Error code: 400 - Unsupported value: 'temperature' does not support 0")
            msg = types.SimpleNamespace(content='{"complete": false, "relation": "less"}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model,
                                         system_fingerprint=None)

    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    from jaldi.labels.real_judge import OpenAIJudge

    j = OpenAIJudge("reasoner", str(tmp_path / "c.jsonl"), workers=1)
    assert [x.relation for x in j.batch([("a", "a b"), ("c", "c d")])] == ["less", "less"]
    assert j.dropped_params == {"temperature"} and len(seen) == 3  # one rejected call, then two clean ones


def test_openai_judge_survives_output_limit_and_bad_items(tmp_path, monkeypatch):
    import types

    class BadRequestError(Exception):
        pass

    def reply(model, text):
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model, system_fingerprint=None)

    class _Completions:
        def create(self, model, messages, **kw):
            c = messages[-1]["content"]
            if 'PARTIAL: "long"' in c and kw["max_completion_tokens"] < 4000:
                raise BadRequestError("Error code: 400 - Could not finish the message because max_tokens or model "
                                      "output limit was reached.")
            if 'PARTIAL: "broken"' in c:
                raise BadRequestError("Error code: 400 - something else went wrong")
            return reply(model, '{"complete": true, "relation": "same"}')

    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    from jaldi.labels.real_judge import OpenAIJudge

    cache = tmp_path / "c.jsonl"
    j = OpenAIJudge("m", str(cache), workers=2)
    out = j.batch([("long", "long x"), ("broken", "broken x"), ("fine", "fine x")])
    assert [x.relation for x in out] == ["same", "less", "same"]  # failed item -> conservative 'less'
    assert j.budget_raises == 1 and j.errors["BadRequestError"] == 1 and j.parse_failures == 1
    assert len(cache.read_text().splitlines()) == 2  # the failed item is not cached, a re-run retries it


def test_judge_prompt_examples_are_balanced_across_languages():
    from jaldi.labels.real_judge import PROMPT

    ex = [ln for ln in PROMPT.splitlines() if ln.startswith("PARTIAL: \"") and "->" in ln]
    rels = [ln.rsplit('"relation": "', 1)[1].split('"')[0] for ln in ex]
    assert len(ex) == 18 and all(rels.count(r) == 6 for r in ("same", "less", "conflict"))
    deva = [ln for ln in ex if any("\u0900" <= ch <= "\u097f" for ch in ln)]
    assert len(deva) == 6 and sorted(ln.rsplit('"relation": "', 1)[1][:4] for ln in deva) == \
        ["conf", "conf", "less", "less", "same", "same"]


def test_conflict_cause_split():
    from jaldi.eval.real_m1 import flip, late_flip, prefix_status

    f = "Yes I'm also looking for a train from Cambridge to Kingsland"
    assert prefix_status("Yes. I'm also looking for a train from", f) == "prefix"
    assert prefix_status("Yes. I'm also looking for a train from Canada", f) == "last_word"
    assert prefix_status("Yes I'm also booking for a train from Canada", f) == "revised"
    t = {"final_text": "mujhe kal ki booking cancel nahi karni", "partials": [
        {"text": "mujhe kal ki booking cancel", "actionable": 1, "contradicts": 1},
        {"text": "mujhe kal ki booking cancel na", "actionable": 1, "contradicts": 1}]}
    assert flip(t, "prefix") and flip(t, "last_word") and not flip(t, "revised")
    assert late_flip(t, 2, "prefix") and not late_flip(t, 1, "prefix")


def _emissions(path: list[int], V: int, sharp: float = 8.0) -> np.ndarray:
    """Frame log-probs that strongly prefer the given per-frame token ids."""
    logits = np.zeros((len(path), V))
    logits[np.arange(len(path)), path] = sharp
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def test_ctc_viterbi_recovers_word_times():
    from jaldi.asr.align import ctc_viterbi, fill_missing, word_spans

    blank, sep, a, b, c = 0, 1, 2, 3, 4
    # frames: blank blank a a sep b b blank c blank  -> words "ab" (frames 2-5? no: 'a' then sep), "bc"
    path = [blank, blank, a, a, sep, b, b, blank, c, blank]
    logp = _emissions(path, 5)
    targets, owner = [a, sep, b, c], [0, -1, 1, 1]
    frames = ctc_viterbi(logp, targets, blank)
    assert frames == [-1, -1, 0, 0, 1, 2, 2, -1, 3, -1]
    spans = word_spans(frames, owner, 2, 20.0)
    assert spans == [(40.0, 80.0), (100.0, 180.0)]
    filled, miss = fill_missing([(0.0, 40.0), None, (100.0, 140.0)])
    assert miss == 1 and filled[1] == (40.0, 100.0)
    assert ctc_viterbi(_emissions([blank, a], 5), [a, b, c], blank) is None  # too short to spell


def test_oracle_partials_are_word_prefixes_and_end_complete():
    from jaldi.asr.real_partials import oracle_from_words
    from jaldi.eval.real_m1 import prefix_status

    timed = [("mujhe", 0, 300), ("kal", 320, 500), ("ki", 520, 600), ("booking", 620, 1000),
             ("cancel", 1020, 1400), ("nahi", 1420, 1700), ("karni", 1720, 2100)]
    parts = oracle_from_words(timed, 2600, 200)
    final = " ".join(w for w, _, _ in timed)
    assert parts[0]["text"] == "mujhe" and parts[-1]["t_ms"] == 2600 and parts[-1]["text"] == final
    assert all(prefix_status(p["text"], final) == "prefix" for p in parts)
    at_1600 = next(p for p in parts if p["t_ms"] == 1600)
    assert at_1600["text"] == "mujhe kal ki booking cancel"  # 'nahi' still being spoken -> not yet in
    wav = np.zeros(int(2.6 * SR), np.float32)
    wav[: int(2.1 * SR)] = 0.3 * np.sin(np.arange(int(2.1 * SR)) * 0.05)
    with_audio = oracle_from_words(timed, 2600, 200, wav)
    assert all("silence_ms" in p for p in with_audio) and with_audio[-1]["silence_ms"] >= 400


def test_stable_partials_drop_the_last_word_except_at_end(tmp_path):
    from jaldi.asr.real_partials import stable_partials

    rec = {"id": "x", "eot_ms": 1000, "final_text": "find an expensive one", "partials": [
        {"t_ms": 200, "text": "find"}, {"t_ms": 600, "text": "find an expense"},
        {"t_ms": 1000, "text": "find an expensive one"}]}
    (tmp_path / "p.jsonl").write_text(json.dumps(rec))
    r = stable_partials(str(tmp_path / "p.jsonl"), str(tmp_path / "s.jsonl"))
    out = read_jsonl(tmp_path / "s.jsonl")[0]["partials"]
    assert [p["text"] for p in out] == ["find an", "find an expensive one"] and r["partials_dropped_empty"] == 1


def test_completeness_judge_and_cut_off_turns_are_dropped(tmp_path, monkeypatch):
    import types

    class _Completions:
        def create(self, model, messages, **kw):
            assert "complete utterance" in messages[0]["content"]
            cut = messages[-1]["content"].rstrip('"').endswith(" एक")
            msg = types.SimpleNamespace(content=f'{{"complete_utterance": {"false" if cut else "true"}}}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model, system_fingerprint=None)

    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    from jaldi.labels.real_judge import CompletenessJudge

    j = CompletenessJudge("m", str(tmp_path / "c.jsonl"), workers=2)
    assert j.check(["कितना बड़ा रूम है", "आर सी बुक का कॉपी भेज दो एक"]) == [True, False]

    man = [{"id": "a", "lang": "hi", "text": "x y z", "split": "train", "speaker": "s"},
           {"id": "b", "lang": "hi", "text": "x y z", "split": "train", "speaker": "s"}]
    parts = [{"id": i, "eot_ms": 1000, "speech_end_ms": 500, "final_text": "x y z", "full_clip_text": "x y z",
              "partials": [{"t_ms": 200, "text": "x"}, {"t_ms": 1000, "text": "x y z"}]} for i in "ab"]
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps(r) for r in man))
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(r) for r in parts))
    (tmp_path / "fc.jsonl").write_text(json.dumps({"id": "b", "lang": "hi", "complete": False}))
    meta = build_real_labels(str(tmp_path / "m.jsonl"), str(tmp_path / "p.jsonl"), str(tmp_path / "l.jsonl"),
                             LexicalJudge(), complete_path=str(tmp_path / "fc.jsonl"))
    assert meta["n_turns"] == 1 and meta["dropped"] == {"final_cut_off_hi": 1}


def test_openai_judge_retries_empty_reply_with_bigger_budget(tmp_path, monkeypatch):
    import types

    budgets = []

    class _Completions:
        def create(self, model, messages, **kw):
            budgets.append(kw["max_completion_tokens"])
            text = "" if kw["max_completion_tokens"] < 4000 else '{"complete": true, "relation": "conflict"}'
            msg = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model, system_fingerprint=None)

    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    from jaldi.labels.real_judge import OpenAIJudge

    j = OpenAIJudge("m", str(tmp_path / "c.jsonl"), workers=1)
    assert [x.relation for x in j.batch([("a b", "a b c")])] == ["conflict"]
    assert budgets == [400, 4000] and j.parse_failures == 0 and j.budget_raises == 1


def test_time_based_late_flip_does_not_penalise_multiword_verb_groups():
    from jaldi.eval.real_m1 import late_flip, late_flip_frac, late_flip_time

    t = {"final_text": "kal ki booking cancel nahi karni hai", "speech_end_ms": 3000, "eot_ms": 3500,
         "partials": [{"t_ms": 400, "text": "kal", "actionable": 0, "contradicts": 0},
                      {"t_ms": 2500, "text": "kal ki booking cancel", "actionable": 1, "contradicts": 1}]}
    assert not late_flip(t, 2, "prefix")          # 3 words still to come: the word count misses it
    assert late_flip_time(t, 1000.0, "prefix")    # but it is within the last second of speech
    assert late_flip_frac(t, 0.25, "prefix")      # and within the last quarter of the turn


def test_parse_judgement_conflict_type():
    j = parse_judgement('{"complete": true, "relation": "conflict", "type": "negation"}')
    assert j.relation == "conflict" and j.ctype == "negation"
    assert parse_judgement('{"complete": true, "relation": "conflict", "type": "weird"}').ctype == "other"
    assert parse_judgement('{"complete": false, "relation": "less", "type": null}').ctype is None


def test_cluster_bootstrap_is_wider_when_one_speaker_dominates():
    from jaldi.eval.real_m1 import gap_ci, gap_ci_grouped

    a = [1.0] * 30 + [0.0] * 30          # 30 flips all from one speaker
    ga = ["s0"] * 30 + [f"a{i}" for i in range(30)]
    b = [0.0] * 60
    gb = [f"b{i}" for i in range(60)]
    m, lo, hi = gap_ci_grouped(a, ga, b, gb, n=500)
    m2, lo2, hi2 = gap_ci(a, b, n=500)
    assert abs(m - 0.5) < 1e-9 and abs(m2 - 0.5) < 1e-9
    assert (hi - lo) > 2 * (hi2 - lo2)   # clustered interval is much wider


def test_robustness_sampling_agreement_and_summary(tmp_path):
    from jaldi import cli

    turns = [{"lang": lg, "final_text": f"a b {lg} {i}", "speaker": f"{lg}{i}", "partials": [
        {"text": "a", "relation": "less", "actionable": 0},
        {"text": "a b", "relation": "conflict" if i % 4 == 0 else "same", "actionable": 1},
        {"text": f"a b {lg} {i}", "relation": "same", "actionable": 1}]} for lg in ("en", "hi") for i in range(12)]
    lp = tmp_path / "labels_oracle.jsonl"
    lp.write_text("\n".join(json.dumps(t) for t in turns))
    rows = cli._sample_pairs(lp, 20)
    assert len(rows) == 20 and sum(r["relation"] == "conflict" for r in rows) == 6  # all conflicts kept
    same = cli._agreement(rows, [Judgement(r["complete"], r["relation"]) for r in rows])
    assert same["agreement"] == 1.0 and same["conflict_kept_hi"] == 1.0
    res = tmp_path / "res"
    res.mkdir()
    (res / "m1_real_oracle.json").write_text(json.dumps({"by_lang": {"hi": {
        "n_turns": 1, "n_speakers": 1, "by_cause": {"prefix": {"flip_rate": [0, 0, 0]}},
        "meaning_flip_rate": [0, 0, 0]}}, "gap_vs_base": {}}))
    cfg = Config(data_dir=str(tmp_path), results_dir=str(res))
    cli.cmd_real_summary(cfg, None)
    assert "oracle" in json.loads((res / "summary.json").read_text())
