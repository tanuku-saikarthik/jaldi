"""Word timings for a KNOWN transcript (CTC forced alignment), for the ASR-free "oracle" condition.

A wav2vec2 CTC model gives per-frame log-probabilities over characters; Viterbi finds the most likely
monotonic path that spells the reference transcript, which gives each word a start and end time.
The Viterbi is plain numpy (no torchaudio dependency). Same algorithm for every language, only the
acoustic model differs (English: facebook/wav2vec2-base-960h, Hindi: ai4bharat/indicwav2vec-hindi).

Characters the model cannot spell (digits, other scripts) are skipped; a word with no spellable
character gets a time interpolated between its neighbours and is flagged.
"""

from __future__ import annotations

import unicodedata

import numpy as np

NEG = -1e30


def ctc_viterbi(logp: np.ndarray, targets: list[int], blank: int) -> list[int] | None:
    """Best CTC path for `targets` through frame log-probs `logp` (T, V).

    Returns, for every frame, the index into `targets` that the frame emits, or -1 for a blank frame.
    None if the audio is too short to spell the targets.
    """
    T, L = logp.shape[0], len(targets)
    if L == 0:
        return [-1] * T
    ext = [blank]
    for c in targets:
        ext += [c, blank]
    S = len(ext)
    ext_a = np.asarray(ext)
    # a skip (s-2 -> s) is allowed into a label state whose label differs from the label two states back
    skip_ok = np.zeros(S, bool)
    for s in range(2, S):
        skip_ok[s] = ext[s] != blank and ext[s] != ext[s - 2]
    dp = np.full(S, NEG)
    dp[0] = logp[0, ext[0]]
    if S > 1:
        dp[1] = logp[0, ext[1]]
    back = np.zeros((T, S), np.int32)
    for t in range(1, T):
        stay = dp
        step = np.concatenate([[NEG], dp[:-1]])
        skip = np.where(skip_ok, np.concatenate([[NEG, NEG], dp[:-2]]), NEG)
        cand = np.stack([stay, step, skip])
        arg = np.argmax(cand, axis=0)
        dp = cand[arg, np.arange(S)] + logp[t, ext_a]
        back[t] = np.arange(S) - arg
    end = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    if dp[end] <= NEG / 2:
        return None
    states = [end]
    for t in range(T - 1, 0, -1):
        states.append(back[t, states[-1]])
    states.reverse()
    return [(s - 1) // 2 if s % 2 == 1 else -1 for s in states]


def word_spans(frames: list[int], char_word: list[int], n_words: int, frame_ms: float) -> list[tuple[float, float] | None]:
    """Per-word (start_ms, end_ms) from the frame -> target-index path. None for words with no target."""
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for f, k in enumerate(frames):
        if k < 0 or char_word[k] < 0:
            continue
        w = char_word[k]
        first.setdefault(w, f)
        last[w] = f
    return [(first[w] * frame_ms, (last[w] + 1) * frame_ms) if w in first else None for w in range(n_words)]


def fill_missing(spans: list[tuple[float, float] | None]) -> tuple[list[tuple[float, float]], int]:
    """Interpolate words that had no spellable character between their aligned neighbours."""
    out, missing = list(spans), 0
    for i, s in enumerate(spans):
        if s is not None:
            continue
        missing += 1
        prev_end = next((out[j][1] for j in range(i - 1, -1, -1) if out[j] is not None), 0.0)
        nxt = next((spans[j][0] for j in range(i + 1, len(spans)) if spans[j] is not None), prev_end)
        out[i] = (prev_end, max(prev_end, nxt))
    return out, missing


class CTCAligner:
    """wav2vec2-style CTC model + Viterbi. align(wav_16k, text) -> [(word, start_ms, end_ms)], info."""

    def __init__(self, model_id: str, upper: bool = False, device: str | None = None):
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoModelForCTC,
            Wav2Vec2CTCTokenizer,
            Wav2Vec2FeatureExtractor,
        )

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Load tokenizer and feature extractor directly: some repos (e.g. ai4bharat/indicwav2vec-hindi) declare a
        # processor with an n-gram LM (pyctcdecode + kenlm) that alignment does not need.
        self.tok = Wav2Vec2CTCTokenizer.from_pretrained(model_id)
        try:
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        except OSError:
            self.fe = Wav2Vec2FeatureExtractor(sampling_rate=16000, do_normalize=True, return_attention_mask=False)
        self.model = AutoModelForCTC.from_pretrained(model_id).to(self.device).eval()
        self.vocab = self.tok.get_vocab()
        self.blank = self.tok.pad_token_id
        self.sep = self.vocab.get("|")
        self.upper = upper
        self.model_id = model_id

    def _targets(self, words: list[str]) -> tuple[list[int], list[int]]:
        tgt, owner = [], []
        for wi, w in enumerate(words):
            w = unicodedata.normalize("NFC", w.upper() if self.upper else w)
            ids = [self.vocab[c] for c in w if c in self.vocab and self.vocab[c] != self.blank]
            if ids and tgt and self.sep is not None:
                tgt.append(self.sep)
                owner.append(-1)
            tgt += ids
            owner += [wi] * len(ids)
        return tgt, owner

    def align(self, wav: np.ndarray, words: list[str]) -> tuple[list[tuple[str, float, float]] | None, dict]:
        x = self.fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        with self.torch.no_grad():
            logits = self.model(x).logits[0].float()
        logp = self.torch.log_softmax(logits, -1).cpu().numpy()
        frame_ms = 1000 * len(wav) / 16000 / logp.shape[0]
        tgt, owner = self._targets(words)
        frames = ctc_viterbi(logp, tgt, self.blank)
        if frames is None or not tgt:
            return None, {"reason": "too_short" if tgt else "no_spellable_chars"}
        score = float(np.mean([logp[f, tgt[k] if k >= 0 else self.blank] for f, k in enumerate(frames)]))
        spans, missing = fill_missing(word_spans(frames, owner, len(words), frame_ms))
        return [(w, a, b) for w, (a, b) in zip(words, spans, strict=True)], {"score": score, "interpolated": missing}
