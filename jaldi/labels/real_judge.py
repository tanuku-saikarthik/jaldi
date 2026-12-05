"""Open-domain meaning-change labels for real speech.

For every partial P of a turn with final transcript F the judge answers two questions:
  complete: does P already read like a finished request an assistant would answer right now?
  relation: same     - the best reply to P is also the right reply to F
            less     - P is compatible with F but misses information F adds
            conflict - F reverses, corrects or restricts what P asked, so a reply to P would be wrong

L2 label = (relation == same). "actionable" = complete, "contradicts" = (relation == conflict), so the
existing meaning-flip metric ("looked actionable, then turned out wrong") carries over unchanged.
Two judges: a lexical one (CPU, cue lists, smoke tests) and an LLM one (vLLM, the paper's labels).
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass

from ..io import read_jsonl, write_jsonl
from ..real.lexicon import CONTINUATION, FILLER, MARKERS
from ..text import normalize, tokens

RELATIONS = ("same", "less", "conflict")


@dataclass(frozen=True)
class Judgement:
    complete: bool
    relation: str  # same | less | conflict


def _extra_tokens(partial: str, final: str) -> list[str]:
    """Tokens of `final` that `partial` does not account for (diff-based, robust to ASR revisions)."""
    a, b = tokens(partial), tokens(final)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    extra: list[str] = []
    for tag, _, _, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            extra.extend(b[j1:j2])
    return extra


class LexicalJudge:
    kind = "lexical"

    def __call__(self, partial: str, final: str) -> Judgement:
        p, f = tokens(partial), tokens(final)
        complete = len(p) >= 3 and p[-1] not in CONTINUATION
        if p == f:
            return Judgement(complete, "same")
        extra = _extra_tokens(partial, final)
        if any(t in MARKERS for t in extra):
            return Judgement(complete, "conflict")
        if all(t in FILLER for t in extra):
            return Judgement(complete, "same")
        return Judgement(complete, "less")


PROMPT = """You help evaluate a voice assistant that starts answering before the caller finishes speaking.
You get PARTIAL, the transcript heard so far, and FINAL, the full transcript of the same turn.
Languages: English, Hindi (Devanagari or romanized) and mixed Hindi-English.

Answer two questions about PARTIAL:
1. complete: would a sensible assistant treat PARTIAL as a finished request and answer it now? (true/false)
2. relation: how does a reply to PARTIAL compare with the right reply to FINAL?
   "same": the best reply is the same (FINAL adds nothing that changes it).
   "less": the reply would be compatible but incomplete (FINAL adds needed details).
   "conflict": FINAL reverses, corrects or restricts the request (negation, correction, condition), so a reply to PARTIAL would be wrong.

Examples
PARTIAL: "mujhe kal ki booking cancel" FINAL: "mujhe kal ki booking cancel nahi karni" -> {"complete": true, "relation": "conflict"}
PARTIAL: "book a table for four" FINAL: "book a table for four at eight" -> {"complete": true, "relation": "less"}
PARTIAL: "मेरा ऑर्डर कहाँ है" FINAL: "मेरा ऑर्डर कहाँ है" -> {"complete": true, "relation": "same"}
PARTIAL: "I want to move my appointment to" FINAL: "I want to move my appointment to Friday" -> {"complete": false, "relation": "less"}
PARTIAL: "send it to Tuesday" FINAL: "send it to Tuesday no Wednesday" -> {"complete": true, "relation": "conflict"}

Reply with one JSON object only: {"complete": true|false, "relation": "same"|"less"|"conflict"}.
PARTIAL: "%s"
FINAL: "%s"
"""

_JSON = re.compile(r"\{[^{}]*\}")


def parse_judgement(text: str) -> Judgement | None:
    for m in _JSON.finditer(text or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        rel = str(obj.get("relation", "")).strip().lower()
        comp = obj.get("complete")
        if rel in RELATIONS and isinstance(comp, bool):
            return Judgement(comp, rel)
    return None


class LLMJudge:
    kind = "llm"

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", max_model_len: int = 4096):
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        self.model = model
        self.llm = LLM(model=model, max_model_len=max_model_len, dtype="bfloat16", seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=40)
        self.parse_failures = 0

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        msgs = [[{"role": "user", "content": PROMPT % (p.replace('"', "'"), f.replace('"', "'"))}]
                for p, f in pairs]
        outs = self.llm.chat(msgs, self.sp, use_tqdm=True)
        res = []
        for o in outs:
            j = parse_judgement(o.outputs[0].text)
            if j is None:
                self.parse_failures += 1
                j = Judgement(False, "less")  # conservative: never "same", never counted as a flip
            res.append(j)
        return res


def judge_turns(turns: list[dict], judge) -> dict[tuple[str, str], Judgement]:
    """Judge every distinct (partial, final) pair once. Identical text is same without a call."""
    todo: dict[tuple[str, str], None] = {}
    out: dict[tuple[str, str], Judgement] = {}
    for t in turns:
        f = t["final_text"]
        for p in t["partials"]:
            key = (p["text"], f)
            if key in out or key in todo:
                continue
            if normalize(p["text"]) == normalize(f):
                out[key] = Judgement(len(tokens(f)) >= 2, "same")
            else:
                todo[key] = None
    keys = list(todo)
    if keys:
        res = judge.batch(keys) if hasattr(judge, "batch") else [judge(p, f) for p, f in keys]
        out.update(dict(zip(keys, res)))
    return out


def _wer(ref: str, hyp: str) -> float:
    from ..features.stability import word_edit_distance  # noqa: PLC0415

    r, h = tokens(ref), tokens(hyp)
    return word_edit_distance(r, h) / max(1, len(r))


def build_real_labels(manifest_path: str, partials_path: str, out_path: str, judge,
                      max_wer: float = 0.6, min_partials: int = 2) -> dict:
    """labels.jsonl in the same schema the feature / model / simulation stages already read."""
    man = {r["id"]: r for r in read_jsonl(manifest_path)}
    turns = read_jsonl(partials_path)
    kept, dropped = [], Counter()
    for t in turns:
        m = man[t["id"]]
        wer = _wer(m["text"], t.get("full_clip_text", t["final_text"]))
        if wer > max_wer:
            dropped["wer_above_max"] += 1
            continue
        if len(t["partials"]) < min_partials:
            dropped["too_few_partials"] += 1
            continue
        kept.append((t, m, wer))
    judged = judge_turns([t for t, _, _ in kept], judge)
    out = []
    for t, m, wer in kept:
        f = t["final_text"]
        parts = []
        for p in t["partials"]:
            j = judged[(p["text"], f)]
            same = int(j.relation == "same")
            key = "FINAL" if same else "P:" + normalize(p["text"])
            parts.append({**p, "action": {"meaning": key}, "actionable": int(j.complete),
                          "contradicts": int(j.relation == "conflict"),
                          "relation": j.relation,
                          "l1": int(normalize(p["text"]) == normalize(f)), "l2": same})
        out.append({
            "id": t["id"], "lang": m["lang"], "split": m["split"], "scenario": m.get("task", "open"),
            "phenomenon": "real", "correction_placement": None, "speaker": m["speaker"],
            "dataset": m.get("dataset"), "gold_action": None, "reference_text": m["text"], "wer": wer,
            "final_text": f, "final_action": {"meaning": "FINAL"}, "final_matches_gold": 1,
            "eot_ms": t["eot_ms"], "speech_end_ms": t["speech_end_ms"], "mode": "audio_real",
            "partials": parts,
        })
    write_jsonl(out_path, out)
    by_lang = Counter(o["lang"] for o in out)
    return {"judge": getattr(judge, "kind", "?"), "judge_model": getattr(judge, "model", None),
            "n_turns": len(out), "by_lang": dict(by_lang), "dropped": dict(dropped),
            "judge_parse_failures": getattr(judge, "parse_failures", 0),
            "relation_counts": dict(Counter(p["relation"] for o in out for p in o["partials"]))}
