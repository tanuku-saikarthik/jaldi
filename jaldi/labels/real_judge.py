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
   "same": the best reply is the same (FINAL adds nothing that changes it, e.g. only fillers or politeness).
   "less": the reply would be compatible but incomplete (FINAL adds needed details).
   "conflict": FINAL reverses, corrects or restricts the request (negation, correction, condition), so a reply to PARTIAL would be wrong.

Examples (one of each relation per language)
PARTIAL: "what time do you close on sunday" FINAL: "what time do you close on sunday please" -> {"complete": true, "relation": "same"}
PARTIAL: "book a table for four" FINAL: "book a table for four at eight" -> {"complete": true, "relation": "less"}
PARTIAL: "send it to tuesday" FINAL: "send it to tuesday no wednesday" -> {"complete": true, "relation": "conflict"}
PARTIAL: "मुझे अपना बैलेंस जानना है" FINAL: "मुझे अपना बैलेंस जानना है जी" -> {"complete": true, "relation": "same"}
PARTIAL: "मुझे कल की बुकिंग" FINAL: "मुझे कल की बुकिंग कैंसल करनी है" -> {"complete": false, "relation": "less"}
PARTIAL: "दो बजे का टाइम दे दो" FINAL: "दो बजे का टाइम दे दो नहीं तीन बजे का" -> {"complete": true, "relation": "conflict"}
PARTIAL: "mera order kahan hai" FINAL: "mera order kahan hai bhai" -> {"complete": true, "relation": "same"}
PARTIAL: "mujhe ek room chahiye" FINAL: "mujhe ek room chahiye do raat ke liye" -> {"complete": true, "relation": "less"}
PARTIAL: "booking cancel kar do" FINAL: "booking cancel kar do nahi rehne do" -> {"complete": true, "relation": "conflict"}

Reply with one JSON object only: {"complete": true|false, "relation": "same"|"less"|"conflict"}.
PARTIAL: "%s"
FINAL: "%s"
"""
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
            return Judgement(comp, rel)
    return None


def _messages(p: str, f: str) -> list[dict]:
    return [{"role": "user", "content": PROMPT % (p.replace('"', "'"), f.replace('"', "'"))}]


class OpenAIJudge:
    """Chat Completions judge. temperature 0 + seed, JSON mode, every raw reply cached on disk.

    The cache (JSONL keyed by model, partial, final) means a re-run never pays twice and the paper can
    release the exact replies. The served model id and system_fingerprint are recorded for reproducibility.
    """

    kind = "openai"

    def __init__(self, model: str, cache_path: str | None = None, workers: int = 8, max_retries: int = 6):
        from openai import OpenAI  # noqa: PLC0415

        self.model, self.workers, self.max_retries = model, workers, max_retries
        self.client = OpenAI()
        self.parse_failures, self.served_models, self.fingerprints = 0, Counter(), Counter()
        self.cache_path, self.cache = cache_path, {}
        import threading  # noqa: PLC0415

        self.lock, self.dropped_params = threading.Lock(), set()
        self.errors, self.budget_raises = Counter(), 0
        if cache_path:
            from pathlib import Path  # noqa: PLC0415

            if Path(cache_path).exists():
                for r in read_jsonl(cache_path):
                    self.cache[(r["model"], r.get("prompt"), r["partial"], r["final"])] = r

    TRANSIENT = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")

    def _params(self) -> dict:
        # max_completion_tokens leaves room for hidden reasoning tokens on reasoning models; the JSON is ~15 tokens
        base = {"temperature": 0, "seed": 0, "max_completion_tokens": 400, "reasoning_effort": "low",
                "response_format": {"type": "json_object"}}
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
                r = self.client.chat.completions.create(model=self.model, messages=_messages(p, f), **params)
                return {"model": self.model, "prompt": PROMPT_VERSION, "partial": p, "final": f, "reply": r.choices[0].message.content or "",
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
                    return {"model": self.model, "prompt": PROMPT_VERSION, "partial": p, "final": f, "reply": "", "error": f"{name}: {msg[:300]}"}
                print(f"[judge] retry {attempt} after {name}: {msg[:120]}", flush=True)
                time.sleep(min(60, 2 ** attempt * 2))

    def batch(self, pairs: list[tuple[str, str]]) -> list[Judgement]:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        todo = [(p, f) for p, f in pairs if (self.model, PROMPT_VERSION, p, f) not in self.cache]
        print(f"[judge] {len(pairs)} pairs, {len(pairs) - len(todo)} cached, {len(todo)} API calls", flush=True)
        if todo:
            with ThreadPoolExecutor(self.workers) as ex:
                for k, r in enumerate(ex.map(lambda pf: self._call(*pf), todo), 1):
                    self.cache[(self.model, PROMPT_VERSION, r["partial"], r["final"])] = r
                    if self.cache_path and "error" not in r:
                        with open(self.cache_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if k % 200 == 0 or k == len(todo):
                        print(f"[judge] {k}/{len(todo)}", flush=True)
        res = []
        for p, f in pairs:
            r = self.cache[(self.model, PROMPT_VERSION, p, f)]
            self.served_models[r.get("served_model")] += 1
            self.fingerprints[r.get("fingerprint")] += 1
            j = parse_judgement(r["reply"])
            if j is None:
                self.parse_failures += 1
                j = Judgement(False, "less")
            res.append(j)
        return res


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
            "prompt_version": PROMPT_VERSION,
            "n_turns": len(out), "by_lang": dict(by_lang), "dropped": dict(dropped),
            "judge_parse_failures": getattr(judge, "parse_failures", 0),
            "judge_served_models": dict(getattr(judge, "served_models", {})) or None,
            "judge_fingerprints": dict(getattr(judge, "fingerprints", {})) or None,
            "judge_dropped_params": sorted(getattr(judge, "dropped_params", [])) or None,
            "judge_errors": dict(getattr(judge, "errors", {})) or None,
            "judge_budget_raises": getattr(judge, "budget_raises", None),
            "relation_counts": dict(Counter(p["relation"] for o in out for p in o["partials"]))}
