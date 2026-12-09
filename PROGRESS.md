# PROGRESS

Last updated: 2026-10-23. Numbers live in `results/*.json` and the README results block (generated
by `python -m jaldi.cli report`). This file tracks status, not results.

## Status by stage

| Stage | What | Status | Gate |
|---|---|---|---|
| 1 | Template corpus, en/hi/hinglish, 6 scenarios, 5 phenomena | ✅ done (CPU) | PASS: 1,800 turns, 0 invalid gold actions; rule extractor recovers gold on 100% of final transcripts |
| 2 | Indic Parler-TTS per chunk + pause assembly + optional telephony | 🟡 code written, **not run** (needs GPU) | — |
| 3 | Partials | ✅ text-sim mode (CPU); 🟡 audio mode (prefix ASR + VAD + prosody + turn detector) written, **not run** | PASS (text-sim): final partial == final transcript, ≥3 partials/turn |
| 4 | L1/L2 labels + M1 analysis | ✅ rule labels (CPU); 🟡 vLLM labeller written, **not run** | PASS: final action == gold on 100% (rule extractor on clean text, so this is trivially true here) |
| 5 | Causal features | ✅ done | PASS: leakage tests (truncation + future edits) green |
| 6 | LightGBM ×5 seeds + isotonic, L1/L2, ablations | ✅ done; 🟡 MuRIL encoder + fusion written, **not run** | PASS on smoke data (see caveat below) |
| 7 | Policy simulation, baselines, budgets, cost view, TTR sensitivity | ✅ done | — |
| 8 | Gradio demo (replay + live CPU) | ✅ replay verified headless; live mode needs `.[demo,gpu]`, not run here | — |
| 9 | README, plots, thread, demo script (all generated from results) | ✅ done for the smoke run | — |
| Stretch | `docs/integration.md` (Bolna hook) | ✅ Bolna read at `7de6108`; pipecat not read | — |

## What the smoke run is and is not

- **It is:** an end-to-end check of the pipeline plus the *shape* of the result on templates. Verb-final
  word order gives Hindi/Hinglish more negation flips AND more headroom. A pause rule is
  word-order-blind; a learned policy can use the headroom.
- **It is not:** evidence about real callers or real ASR. Template text makes the cues nearly
  deterministic, so AUROC (~0.96 L2, ~0.99 L1) is far above what real speech will give. The gate
  passing here means little; the GPU run is the real test.

## Real-speech track (branch `real-speech-track`, 2026-12-05)

Added because template/TTS evidence cannot support a paper: flips come from where the templates put
"nahi", and AUROC is unrealistically high. The new track replaces TTS with human speech and the
scenario-schema labeller with an open-domain judge.

- **Done and tested on CPU (fake ASR, synthetic audio; 24 tests pass):** dataset adapters
  (`real/sources.py`: IndicVoices Hindi preset, SpokenWOZ, local recordings, custom HF), speaker-disjoint
  splits, 8 kHz channel matching, prefix-ASR partials for real clips (`asr/real_partials.py`, shares
  `prefix_partials` with the TTS track; a test shows partials ignore future audio), judge
  (`labels/real_judge.py`: lexical cross-check + vLLM judge, complete / same|less|conflict),
  real M1 (`eval/real_m1.py`: flip and late-flip@1/2 words, language gaps with bootstrap CIs, pause sweep),
  judge audit export/score (kappa, conflict precision/recall), `scripts/run_real.sh`.
- **Not run:** anything that needs a GPU, Hugging Face or a dataset: IndicVoices/SpokenWOZ loading, Whisper
  prefix ASR on real clips, the vLLM judge, the turn detector. Expect small fixes on the first run.
- **Unverified assumptions:** IndicVoices HF sample rate and `scenario` strings; SpokenWOZ json key names and
  speaker ids; whether IndicVoices conversation sides are separate channels.
- **Known weaknesses to resolve before any claim:** Hinglish tag is a transcript heuristic; English source is
  a different domain/speaker pool (see `docs/datasets.md`); Devanagari reference vs Latin ASR output inflates
  WER (the WER gate only drops turns above 0.6); no `real-report` yet: numbers live in
  `results/real/m1_real.json`, `model.json`, `policy.json`, `judge_audit.json`.
- **Gates for the real run:** final partial == full-clip transcript >= 80%; judge audit kappa and conflict
  precision/recall reported; language-gap CI reported whatever its sign.

## Open issues

1. **None of the GPU code has been executed yet**: `audio/tts.py`, `audio/assemble.py` (I/O
   path), `asr/partials.py`, `labels/action_match.label_with_vllm`, `sim/ttr.py`,
   `models/text_encoder.py`, `features/turn_detector.py`, `asr/streaming_api.deepgram_partials`.
   Expect small fixes on the first Colab run (library versions, Parler batch output shape).
2. **Parler speaker names** in `corpus/lexicon.py::SPEAKERS` must be checked against the model card.
3. **Hinglish ASR script**: Whisper is called with `language="hi"` for Hinglish until `script-check` decides.
4. **Per-language waste**: τ is tuned on all-language val, so English waste can exceed the
   budget while Hindi stays well under it. Try per-language τ (the language is known at runtime).
5. **Pause thresholds above the endpointing delay (500 ms)** can only fire on mid-turn pauses, so at
   tight budgets the "best" pause setting saves ~0 ms. The thread and demo script headline the loosest
   budget (≤1.0 wasted call/turn), where the heuristic is competitive.
6. **Turn detector**: the default is the community Smart Turn Hinglish ONNX. Compare against the
   official pipecat smart-turn release.
7. **Real-speech test set**: the real-speech track (above) replaces the TTS corpus as the evidence base; a ~50-100 turn human-recorded set is still not collected.
8. Partial fidelity check vs a real streaming API needs a provider key. Not run.

## Next steps

1. Run `notebooks/gpu_stages.ipynb` Session A, then B. Fix whatever breaks and log it here.
2. `jaldi report` → README switches from "Smoke run" automatically (mode=audio).
3. Record the human mini test set and report it separately.
4. Per-language τ; feature-group ablation on real audio (prosody and turn-detector features are NaN in the smoke run).

### 2026-12-09 — first real Colab run (English smoke, 150 turns)
- SpokenWOZ layout verified (log[i].words: Word/BeginTime/EndTime in ms; ChannelId unreliable; user = even turns).
- Partials: 150 turns, 21.8 partials/turn, final partial == full-clip transcript 100% (gate PASS).
- Judge step failed: unpinned vLLM resolved to an old build needing libcudart.so.12. Decision: main judge = one GPT
  model for all languages via API (cached replies, model id + fingerprint logged); second judge = open model via
  transformers (`--tag open`). vLLM kept optional.
- Audit made blind (judge labels in a separate key file), 100 rows/language, stratum-weighted scores, optional
  second annotator column (human2_relation) for human-human kappa.
- Known: 8 dialogues -> all in train split; models step is skipped for small runs.

### 2026-12-09 — English smoke result splits by cause; two new conditions
- GPT-6 Luna judge on 133 EN turns: flip (any cause) 59.4%, but by cause: linguistic (partial is a word prefix of
  the final) 3.0% of turns / late<=2 words 0.8%; ASR last-word artifacts 41.4%; other ASR revisions 33.1%.
  229 conflict partials: 9 linguistic, 134 last-word, 86 revised. Prefix-ASR simulation likely exaggerates the
  last-word artifacts vs real streaming ASR (limitation; no streaming key for a fidelity check).
- Real cost of that run from API usage: 2.81M input (97% cached), 212k output (170k reasoning) ~ $0.14.
- Added condition A `oracle` (reference words timed by numpy CTC Viterbi over wav2vec2: EN
  facebook/wav2vec2-base-960h, HI ai4bharat/indicwav2vec-hindi [gated]) = the clean language test, and condition B
  `stable` (ASR partial minus its last word, the usual production fix). Same time grid as `asr`.

### 2026-12-09 — Hindi pilot findings (IndicVoices) and fixes
- IndicVoices hindi columns verified (normalized/verbatim/text, speaker_id, task_name, scenario, duration).
- Samples: some rows are cut mid-sentence (segmentation by pause); "Commands"/"Shopping" tasks are read scripts
  with mismatched labels; heuristic "Hinglish" = mostly "ok/thank you" fillers; transcripts carry <tags>.
- Fixes: Conversation task only; single "hi" bucket with a per-turn codemix score; tags stripped, rows with
  <unintelligible> dropped; new `real-complete` step: the judge model marks each reference turn complete vs
  cut off (same prompt for every language) and cut-off turns are dropped from every condition.
- Known asymmetry to report: EN = caller side only (SpokenWOZ agents are a small recurring pool, so including
  them would break speaker-disjoint splits); HI Conversation rows include both parties (roles not annotated).
