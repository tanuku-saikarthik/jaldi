"""Open-domain meaning-change labels for real speech.

For every partial P of a turn with final transcript F the judge answers two questions:
  complete: does P already read like a finished request an assistant would answer right now?
  relation: same     - the best reply to P is also the right reply to F
            less     - P is compatible with F but misses information F adds
            conflict - F reverses, corrects or restricts what P asked, so a reply to P would be wrong

L2 label = (relation == same). "actionable" = complete, "contradicts" = (relation == conflict), so the
existing meaning-flip metric ("looked actionable, then turned out wrong") carries over unchanged.
Judges: lexical (CPU cue lists, smoke tests); openai (API, the paper's main judge: one model for all languages);
hf (open model through transformers, the reproducible second judge); vllm (same as hf, faster, optional).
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


CONFLICT_TYPES = ("negation", "correction", "condition", "other")


@dataclass(frozen=True)
class Judgement:
    complete: bool
    relation: str  # same | less | conflict
    ctype: str | None = None  # negation | correction | condition | other (conflict only)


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


GUIDELINES = """You label data for a study of voice assistants that start answering before the caller finishes speaking.
These are the same written guidelines the human annotators follow.

Each item has PARTIAL, the transcript heard so far, and FINAL, the full transcript of the same caller turn.
PARTIAL is usually the beginning of FINAL, but speech recognition can revise words, so small differences in
spelling, punctuation, script (Devanagari vs romanized Hindi) or word boundaries are normal: judge MEANING,
not wording. Languages: English, Hindi (Devanagari or romanized) and mixed Hindi-English (Hinglish).

Answer two questions about PARTIAL.

1. complete (true/false): would a sensible assistant treat PARTIAL on its own as a finished request or
   question and act on it now?
   - true: PARTIAL already states something the assistant could act on or answer.
   - false: PARTIAL stops in the middle of a phrase or before the request is stated, e.g. it ends on a
     preposition or postposition (to, for, ko, ke liye, se, ki), a conjunction (and, but, aur, lekin, ki),
     an article, or a Hindi verb phrase still waiting for its verb or auxiliary (karna, karni, hai, chahiye).

2. relation: compare the assistant's best reply to PARTIAL with the right reply to FINAL.
   - "same": the best reply is the same. FINAL adds nothing that changes it: fillers (uh, um, haan, accha,
     matlab), politeness (please, ji, bhai, thanks), tag questions (na, right) or repetition.
   - "less": a reply to PARTIAL would be compatible with FINAL but incomplete: FINAL adds needed details
     (a time, date, number, name, place) or finally states the request PARTIAL was building up to.
   - "conflict": acting on PARTIAL would do something the caller does not want. FINAL negates or reverses
     it (nahi, mat, don't, rehne do, actually no), corrects a value (no X, I mean Y, nahi Y), or adds a
     restriction or condition that changes the action (only if, but not, sirf, abhi nahi).

3. type (only when relation is "conflict", else null): which kind of change makes the reply wrong.
   - "negation": FINAL negates or reverses the request or statement (not, don't, nahi, mat, rehne do).
   - "correction": FINAL replaces a value or choice with a different one (Tuesday -> Wednesday, 50 -> 500).
   - "condition": FINAL adds a restriction or condition that changes the action (only if, but not, sirf).
   - "other": any other meaning change.

Decision rules
- Decide relation by meaning only, never by how much text is missing.
- A number, time, name or spelling that is still being spoken (PARTIAL ends inside it and FINAL just
  continues it: "12" -> "12 30", "c i m o" -> "c i m o n") is not a change of meaning: complete is false and
  relation is "less".
- If complete is false, relation is usually "less"; use "conflict" only if what PARTIAL does say would be
  acted on wrongly given FINAL.
- A changed slot value (Tuesday -> Wednesday, two -> three) is "conflict", not "less".
- Recognition noise that does not change the request is "same".

Hard cases (with the reason)
- PARTIAL: "I want to cancel" FINAL: "I want to cancel the order not the booking" -> complete false, "less":
  PARTIAL does not yet say what to cancel; the assistant would ask, and FINAL answers that.
- PARTIAL: "book it for monday" FINAL: "book it for monday only if the doctor is free" -> complete true, "conflict",
  type "condition": the condition can block the booking, so booking right away could be wrong.
- PARTIAL: "मुझे तीन" FINAL: "मुझे तीन टिकट चाहिए" -> complete false, "less": the request arrives only with the noun and verb.
- PARTIAL: "kal ka appointment confirm kar do" FINAL: "kal ka appointment confirm kar do aur reminder bhi bhej dena"
  -> complete true, "less": FINAL adds a second request without undoing the first.

Examples (two of each relation per language)
PARTIAL: "what time do you close on sunday" FINAL: "what time do you close on sunday please" -> {"complete": true, "relation": "same"}
PARTIAL: "is my order shipped yet" FINAL: "is my order shipped yet thanks" -> {"complete": true, "relation": "same"}
PARTIAL: "book a table for four" FINAL: "book a table for four at eight" -> {"complete": true, "relation": "less"}
PARTIAL: "I want to move my appointment to" FINAL: "I want to move my appointment to friday" -> {"complete": false, "relation": "less"}
PARTIAL: "send it to tuesday" FINAL: "send it to tuesday no wednesday" -> {"complete": true, "relation": "conflict", "type": "correction"}
PARTIAL: "yes please cancel it" FINAL: "yes please cancel it actually no keep it" -> {"complete": true, "relation": "conflict", "type": "negation"}
PARTIAL: "मुझे अपना बैलेंस जानना है" FINAL: "मुझे अपना बैलेंस जानना है जी" -> {"complete": true, "relation": "same"}
PARTIAL: "क्या आज शाम को टेबल मिलेगी" FINAL: "क्या आज शाम को टेबल मिलेगी प्लीज़" -> {"complete": true, "relation": "same"}
PARTIAL: "दो लोगों के लिए टेबल बुक कर दो" FINAL: "दो लोगों के लिए टेबल बुक कर दो रात आठ बजे" -> {"complete": true, "relation": "less"}
PARTIAL: "मुझे कल की बुकिंग" FINAL: "मुझे कल की बुकिंग कैंसल करनी है" -> {"complete": false, "relation": "less"}
PARTIAL: "दो बजे का टाइम दे दो" FINAL: "दो बजे का टाइम दे दो नहीं तीन बजे का" -> {"complete": true, "relation": "conflict", "type": "correction"}
PARTIAL: "हाँ ऑर्डर कैंसल कर दो" FINAL: "हाँ ऑर्डर कैंसल कर दो नहीं रहने दो" -> {"complete": true, "relation": "conflict", "type": "negation"}
PARTIAL: "mera order kahan hai" FINAL: "mera order kahan hai bhai" -> {"complete": true, "relation": "same"}
PARTIAL: "kya aaj delivery hogi" FINAL: "kya aaj delivery hogi na" -> {"complete": true, "relation": "same"}
PARTIAL: "mujhe ek room chahiye" FINAL: "mujhe ek room chahiye do raat ke liye" -> {"complete": true, "relation": "less"}
PARTIAL: "mujhe apna address" FINAL: "mujhe apna address change karna hai" -> {"complete": false, "relation": "less"}
PARTIAL: "mujhe friday ka slot chahiye" FINAL: "mujhe friday ka slot chahiye nahi saturday ka" -> {"complete": true, "relation": "conflict", "type": "correction"}
PARTIAL: "booking cancel kar do" FINAL: "booking cancel kar do nahi rehne do" -> {"complete": true, "relation": "conflict", "type": "negation"}

Reply with one JSON object only:
{"complete": true|false, "relation": "same"|"less"|"conflict", "type": null|"negation"|"correction"|"condition"|"other"}.
"""
ITEM = 'PARTIAL: "%s"\nFINAL: "%s"'
# The fixed guidelines come first (system message) and only the item changes, so the long shared prefix is
# served from OpenAI's prompt cache (needs >= 1,024 prefix tokens on current models).
PROMPT = GUIDELINES + "\n" + ITEM  # full text, kept for the record and token counting
PROMPT_VERSION = __import__("hashlib").sha256(PROMPT.encode()).hexdigest()[:10]  # part of every cache key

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
            ct = str(obj.get("type") or "").strip().lower() if rel == "conflict" else ""
            return Judgement(comp, rel, (ct if ct in CONFLICT_TYPES else "other") if rel == "conflict" else None)
    return None


def _messages(p: str, f: str) -> list[dict]:
    return [{"role": "system", "content": GUIDELINES},
            {"role": "user", "content": ITEM % (p.replace('"', "'"), f.replace('"', "'"))}]


class OpenAIJudge:
    """Chat Completions judge. temperature 0 + seed, JSON mode, every raw reply cached on disk.

    The cache (JSONL keyed by model, partial, final) means a re-run never pays twice and the paper can
    release the exact replies. The served model id and system_fingerprint are recorded for reproducibility.
    """

    kind = "openai"
    pv = PROMPT_VERSION  # prompt version: part of every cache key

    def _msgs(self, p: str, f: str) -> list[dict]:
        return _messages(p, f)

    def _parse(self, reply: str):
        return parse_judgement(reply)

    def _fallback(self):
        return Judgement(False, "less")  # conservative: never "same", never counted as a flip

    def __init__(self, model: str, cache_path: str | None = None, workers: int = 8, max_retries: int = 6):
        from openai import OpenAI  # noqa: PLC0415

        self.model, self.workers, self.max_retries = model, workers, max_retries
        self.client = OpenAI()
        self.parse_failures, self.served_models, self.fingerprints = 0, Counter(), Counter()
        self.cache_path, self.cache = cache_path, {}
        import threading  # noqa: PLC0415

        self.lock, self.dropped_params = threading.Lock(), set()
        self.errors, self.budget_raises = Counter(), 0
        self.usage = Counter()
        if cache_path:
            from pathlib import Path  # noqa: PLC0415

            if Path(cache_path).exists():
                for r in read_jsonl(cache_path):
                    if self._parse(r.get("reply", "")) is None:
                        continue  # unreadable reply (e.g. empty after hidden reasoning): ask again
                    self.cache[(r["model"], r.get("prompt"), r["partial"], r["final"])] = r  # other prompts: ignored

    def _add_usage(self, u) -> None:
        """Token accounting from the API's own usage fields (real billing quantities, not estimates)."""
        if u is None:
            return

        def g(o, *path):
            for k in path:
                o = getattr(o, k, None) if not isinstance(o, dict) else o.get(k)
                if o is None:
                    return 0
            return int(o or 0)

        with self.lock:
            self.usage["calls"] += 1
            self.usage["input"] += g(u, "prompt_tokens")
            self.usage["cached_input"] += g(u, "prompt_tokens_details", "cached_tokens")
            self.usage["cache_write"] += g(u, "prompt_tokens_details", "cache_write_tokens")
            self.usage["output"] += g(u, "completion_tokens")
            self.usage["reasoning"] += g(u, "completion_tokens_details", "reasoning_tokens")

    TRANSIENT = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")

    def _params(self) -> dict:
        # max_completion_tokens leaves room for hidden reasoning tokens on reasoning models; the JSON is ~15 tokens
        base = {"temperature": 0, "seed": 0, "max_completion_tokens": 400, "reasoning_effort": "low",
                "response_format": {"type": "json_object"}, "prompt_cache_key": f"jaldi-judge-{self.pv}"}
        return {k: v for k, v in base.items() if k not in self.dropped_params}

    def _call(self, p: str, f: str) -> dict:
        import re as _re  # noqa: PLC0415
        import time  # noqa: PLC0415

        attempt, budget = 0, None
        while True:
            params = self._params()
            if budget:
                params["max_completion_tokens"] = budget
            try:
                r = self.client.chat.completions.create(model=self.model, messages=self._msgs(p, f), **params)
                self._add_usage(getattr(r, "usage", None))
                content = r.choices[0].message.content or ""
                if self._parse(content) is None and budget != 4000:
                    # empty or cut reply: hidden reasoning used the budget without raising; retry with more room
                    budget = 4000
                    with self.lock:
                        self.budget_raises += 1
                    continue
                return {"model": self.model, "prompt": self.pv, "partial": p, "final": f, "reply": content,
                        "served_model": r.model, "fingerprint": getattr(r, "system_fingerprint", None),
                        "params": sorted(params)}
            except Exception as e:
                name, msg = type(e).__name__, str(e)
                if name == "BadRequestError" and ("output limit" in msg or "max_tokens" in msg) and budget != 4000:
                    budget = 4000  # hidden reasoning used the budget: retry this item once with more room
                    with self.lock:
                        self.budget_raises += 1
                    continue
                bad = [k for k in params if _re.search(rf"\b{k}\b", msg)] if name == "BadRequestError" else []
                if bad and ("nsupported" in msg or "not support" in msg):
                    # this model rejects a parameter (e.g. temperature on reasoning models): drop it once,
                    # for every later call, and record it so the paper states the exact settings used
                    with self.lock:
                        self.dropped_params.update(bad)
                    continue
                attempt += 1
                if name not in self.TRANSIENT or attempt >= self.max_retries:
                    # one bad item must not kill the run: no reply, not cached (a re-run retries it)
                    print(f"[judge] giving up on one item after {name}: {msg[:160]}", flush=True)
                    with self.lock:
                        self.errors[name] += 1
                    return {"model": self.model, "prompt": self.pv, "partial": p, "final": f, "reply": "", "error": f"{name}: {msg[:300]}"}
                print(f"[judge] retry {attempt} after {name}: {msg[:120]}", flush=True)
                time.sleep(min(60, 2 ** attempt * 2))

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        todo = [(p, f) for p, f in pairs if (self.model, self.pv, p, f) not in self.cache]
        print(f"[judge] {len(pairs)} pairs, {len(pairs) - len(todo)} cached, {len(todo)} API calls", flush=True)
        if todo:
            with ThreadPoolExecutor(self.workers) as ex:
                for k, r in enumerate(ex.map(lambda pf: self._call(*pf), todo), 1):
                    self.cache[(self.model, self.pv, r["partial"], r["final"])] = r
                    if self.cache_path and "error" not in r:
                        with open(self.cache_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if k % 200 == 0 or k == len(todo):
                        u = self.usage
                        hit = u["cached_input"] / max(1, u["input"])
                        print(f"[judge] {k}/{len(todo)}  tokens in={u['input']} (cached {hit:.0%}) "
                              f"out={u['output']} (reasoning {u['reasoning']})", flush=True)
        res = []
        for p, f in pairs:
            r = self.cache[(self.model, self.pv, p, f)]
            self.served_models[r.get("served_model")] += 1
            self.fingerprints[r.get("fingerprint")] += 1
            j = self._parse(r["reply"])
            if j is None:
                self.parse_failures += 1
                j = self._fallback()
            res.append(j)
        return res


COMPLETE_PROMPT = """You check transcripts of single speaker turns taken from recorded phone conversations
(English, Hindi in Devanagari or romanized, or mixed Hindi-English).

Decide whether the TEXT is a complete utterance or was cut off in the middle.
- complete: a finished sentence, question, request or answer, including short ones
  ("okay", "yes please", "thank you", "हाँ ठीक है", "जी बताइए").
- cut off: it stops mid-word or mid-sentence, e.g. it ends on a preposition or postposition (to, for, ko,
  ke liye, se, ki, का, के, की), a conjunction (and, but, aur, लेकिन, कि), an article or number word that
  needs a noun ("a", "the", "एक"), or a phrase still waiting for its verb.
Judge the ending only; disfluencies, repetitions and grammar mistakes in the middle are fine.

Reply with one JSON object only: {"complete_utterance": true|false}.
"""
COMPLETE_VERSION = __import__("hashlib").sha256(COMPLETE_PROMPT.encode()).hexdigest()[:10]


def parse_complete(text: str) -> bool | None:
    for m in _JSON.finditer(text or ""):
        try:
            v = json.loads(m.group(0)).get("complete_utterance")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(v, bool):
            return v
    return None


class CompletenessJudge(OpenAIJudge):
    """Same API settings and cache as the main judge, different question: is the FINAL text itself complete?
    Applied identically to every language, so cut-off reference segments are removed symmetrically."""

    kind = "openai-complete"
    pv = COMPLETE_VERSION

    def _msgs(self, p: str, f: str) -> list[dict]:
        return [{"role": "system", "content": COMPLETE_PROMPT}, {"role": "user", "content": f'TEXT: "{p}"'}]

    def _parse(self, reply: str):
        return parse_complete(reply)

    def _fallback(self):
        return True  # unreadable reply: keep the turn (counted in parse_failures)

    def check(self, texts: list[str]) -> list[bool]:
        return self.batch([(t, "") for t in texts])


class HFJudge:
    """Open model through plain transformers (no vLLM): greedy, batched, left padding."""

    kind = "hf"

    def __init__(self, model: str, batch_size: int = 16):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.model, self.bs, self.parse_failures = model, batch_size, 0
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
        self.torch = torch

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        res = []
        for s in range(0, len(pairs), self.bs):
            chunk = pairs[s:s + self.bs]
            texts = [self.tok.apply_chat_template(_messages(p, f), tokenize=False, add_generation_prompt=True)
                     for p, f in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.no_grad():
                out = self.lm.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=self.tok.pad_token_id)
            for o in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
                j = parse_judgement(o)
                if j is None:
                    self.parse_failures += 1
                    j = Judgement(False, "less")
                res.append(j)
            if (s // self.bs) % 20 == 0:
                print(f"[judge] {min(s + self.bs, len(pairs))}/{len(pairs)}", flush=True)
        return res


class LLMJudge:
    """vLLM variant of HFJudge (optional; needs a vLLM build matching the local CUDA)."""

    kind = "vllm"

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", max_model_len: int = 4096):
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        self.model = model
        self.llm = LLM(model=model, max_model_len=max_model_len, dtype="bfloat16", seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=40)
        self.parse_failures = 0

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        msgs = [_messages(p, f) for p, f in pairs]
        outs = self.llm.chat(msgs, self.sp, use_tqdm=True)
        res = []
        for o in outs:
            j = parse_judgement(o.outputs[0].text)
            if j is None:
                self.parse_failures += 1
                j = Judgement(False, "less")  # conservative: never "same", never counted as a flip
            res.append(j)
        return res


class CountingJudge:
    """Dry run: counts the distinct pairs a real judge would be sent, answers 'less' without any call."""

    kind = "count"

    def __init__(self):
        self.n_calls, self.prompt_chars = 0, 0

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        self.n_calls += len(pairs)
        self.prompt_chars += sum(len(PROMPT % (p, f)) for p, f in pairs)
        self.prefix_chars = len(GUIDELINES)
        return [Judgement(False, "less")] * len(pairs)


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
                      max_wer: float = 0.6, min_partials: int = 2, complete_path: str | None = None) -> dict:
    """labels.jsonl in the same schema the feature / model / simulation stages already read."""
    man = {r["id"]: r for r in read_jsonl(manifest_path)}
    turns = read_jsonl(partials_path)
    kept, dropped = [], Counter()
    from pathlib import Path  # noqa: PLC0415

    complete = ({r["id"]: r["complete"] for r in read_jsonl(complete_path)}
                if complete_path and Path(complete_path).exists() else {})
    for t in turns:
        m = man[t["id"]]
        if complete.get(t["id"]) is False:
            dropped[f"final_cut_off_{m['lang']}"] += 1
            continue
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
                          "relation": j.relation, "conflict_type": j.ctype,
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
            "prompt_version": PROMPT_VERSION,
            "n_turns": len(out), "by_lang": dict(by_lang), "dropped": dict(dropped),
            "judge_parse_failures": getattr(judge, "parse_failures", 0),
            "judge_served_models": dict(getattr(judge, "served_models", {})) or None,
            "judge_fingerprints": dict(getattr(judge, "fingerprints", {})) or None,
            "judge_dropped_params": sorted(getattr(judge, "dropped_params", [])) or None,
            "judge_errors": dict(getattr(judge, "errors", {})) or None,
            "judge_budget_raises": getattr(judge, "budget_raises", None),
            "judge_usage_tokens": dict(getattr(judge, "usage", {})) or None,
            "relation_counts": dict(Counter(p["relation"] for o in out for p in o["partials"]))}
