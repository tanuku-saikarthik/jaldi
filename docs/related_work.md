# Related work and novelty gate

Status: written from search results and abstracts on 2026-12-05. **Every entry needs a full-text read before
it is cited**; the one-line "overlap" notes are my reading of titles/abstracts, not of the papers.

## Neighbours

| Work (as found) | What it does | Overlap with Jaldi | What it does not do |
|---|---|---|---|
| Endpoint Anticipation (Interspeech 2026) | Predicts the end of turn ahead of time | Same goal: act before the turn ends | End-of-turn timing, not whether the *meaning* will still change |
| LTS-VoiceAgent (EMNLP 2026) | Listen-think-speak style streaming voice agent | Starts reasoning on partial input | No per-language late-change analysis |
| SpeculativeETD / OpenETD (ACL 2026) | Speculative end-of-turn detection benchmark | Speculation framing | End-of-turn labels, not reply validity |
| PredGen | Generates reply speculatively while the user speaks | Same mechanism | Heuristic trigger, English |
| Heartbeat Thinking (arXiv 2610.26233, per search) | Reasons and calls tools from partial transcripts | Same mechanism | English benchmarks, no language effects |
| Hiding Tool Latency via Speculative Execution (arXiv 2610.07641, per search) | Predicts tool calls from partial ASR, rule handling of self-corrections | Self-corrections | No learned calibrated policy, no cross-language measurement |
| Incremental prediction of sentence-final verbs (Findings of EMNLP 2020) | Predicts the verb in verb-final languages for simultaneous interpretation | Verb-final theory precedent | Not a voice-agent policy |
| Hinglish/Indic turn detectors (smart-turn-hinglish variants, TamilEOT, Indic Smart Turn data, pipecat smart-turn) | Audio end-of-turn models | Used as a feature/baseline | No meaning-change measurement |
| NVIDIA voice-agent examples, pipecat speculative prefill | Open implementations | Heuristic speculation | No measurement |

## What is (probably) unclaimed

1. **Measuring late meaning change on real Hindi / Hinglish / English speech** with one judge, one channel and
   CIs. I found no paper that does this for speculation. This is the primary contribution.
2. **A calibrated learned policy** with an honest comparison to pause / stability / turn-detector rules at equal waste.
3. **Free labels**: interim vs final transcripts already exist in call logs.

"Unclaimed" means "not found by me in one search session", not "proven absent". Re-search before submission
(new arXiv papers appear weekly in this area).

## Claims we may make only if the data supports them

| Claim | Needed evidence | If not supported |
|---|---|---|
| Hindi/Hinglish have a higher late-flip rate than English | `m1_real.json` gap CI excludes 0 after domain/channel controls | Report a null/negative result; reframe as "language-independent but domain-dependent" |
| It is word order | Matched-speaker set, or flips concentrated in negation/correction placed after the verb | Say "associated with", not "caused by" |
| A pause rule cannot see it | Pause sweep per language on real speech | Drop the sentence |
| Learned policy beats heuristics | Model gate with non-overlapping CIs on the test split (speaker-disjoint) | Report it as is |
| Labels are reliable | `judge_audit.json` kappa and conflict precision/recall on a hand-labelled sample, plus a second judge model | Do not publish L2 numbers without it |

## Reviewer attack list (answer before submitting)

- TTS removed? Yes: the real track uses human speech. The template/TTS results are kept only as a smoke test.
- Simulated partials: prefix re-decoding is not a streaming model. Needs a fidelity check against a real
  streaming recogniser (Deepgram/AssemblyAI/Soniox key) on ~100 turns, or an explicit limitation.
- Single judge LLM: use two judges and report agreement.
- Language tag for Hinglish is a heuristic; report sensitivity to the threshold.
- Time-to-ready is measured on one local LLM; report the sensitivity grid.
- Domain mismatch between languages: see `docs/datasets.md`.

## Who would care (for outreach after results exist)

Authors of the end-of-turn and speculative-generation papers above; Indic speech groups (AI4Bharat/IIT Madras,
IISc SPIRE lab, IIIT Hyderabad); voice-agent companies working on Indic telephony (Bolna, Sarvam, Josh Talks).
Send a 5-line summary plus the Pareto plot, not the repo link alone. Do this only once the real-speech M1 exists.
