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
    records, skipped = [], 0
    import time  # noqa: PLC0415

    t0 = time.time()
    for k, r in enumerate(rows, 1):
        if k == 1 or k % 10 == 0 or k == len(rows):
            el = time.time() - t0
            eta = el / max(k - 1, 1) * (len(rows) - k + 1) if k > 1 else 0
            print(f"[partials] turn {k}/{len(rows)}  elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min", flush=True)
        wav, sr = sf.read(Path(wav_dir) / r["wav"], dtype="float32")
        assert sr == SR
        name = asr_by_lang[r["lang"]]
        lang = WHISPER_LANG[r["lang"]]
        partials, se, eot, padded = turn_partials(wav, engines[name], lang, td, cfg, batch_size)
        if not partials:
            skipped += 1
            continue
        records.append({"id": r["id"], "mode": "audio_real", "asr": name, "eot_ms": eot,
                        "speech_end_ms": se, "final_text": partials[-1]["text"],
                        "full_clip_text": engines[name]([padded], lang)[0][0], "partials": partials})
    write_jsonl(out_path, records)
    agree = np.mean([normalize(x["final_text"]) == normalize(x["full_clip_text"]) for x in records]) if records else 0
    return {"turns": len(records), "skipped_no_partials": skipped,
            "partials_per_turn": float(np.mean([len(x["partials"]) for x in records])) if records else 0,
            "final_partial_equals_full_clip": float(agree)}
