# Pre-registration of the full run (written before any full-run data exists)

Committed on 2026-12-09, before the full run. The pilot (~120 turns per language) was used only to fix the
pipeline and the metric definitions below; pilot numbers are not reported as results.

## Data
- English: SpokenWOZ (role-play customer-service phone calls), caller turns, up to 1,500 turns.
- Hindi: IndicVoices `hindi`, task `Conversation` only (spontaneous role-play dialogues), up to 1,500 turns,
  at most max(3, N/40) turns per speaker. Splits `valid` then `train`.
- Exclusions, applied identically to both languages: turns shorter than 2 s or longer than 15 s; fewer than
  3 words; reference transcript marked `<unintelligible>` (Hindi only, English has no such tag); reference
  turns judged cut off mid-utterance by the completeness check (same prompt for both languages).
- Code-mixing is recorded per Hindi turn (`codemix` score) for exploratory analysis; no separate Hinglish bucket.

## Conditions (same 200 ms time grid, end of turn = last speech frame + 500 ms)
- **Oracle** (primary): reference words timed by CTC forced alignment; every partial is a word prefix.
- ASR: Whisper large-v3-turbo on audio prefixes. Stable: ASR minus the last (unstable) word.

## Judge
- One model for both languages (GPT-6 Luna via API), fixed guidelines (prompt hash in every output),
  replies cached and released. Robustness: the same model asked again on a 600-pair sample, and an open
  model (Qwen2.5-7B-Instruct) on the same sample.
- Human validation: blind audit (judge labels hidden), 100 oracle items per language plus 50 ASR items,
  two annotators on an overlapping subset; judge-human and human-human agreement reported per language.

## Hypotheses and primary metrics (oracle condition, turn level)
- **H1 (risk):** the share of turns with a *linguistic flip* is higher in Hindi than in English.
  Linguistic flip = some partial that the judge marks complete and whose meaning conflicts with the final
  utterance, and that is an exact word prefix of the final utterance.
- **H1b:** the share of turns whose linguistic flip is of type `negation` is higher in Hindi.
- **H2 (opportunity):** the share of the turn during which the meaning is already final ("headroom share":
  time from the moment the judge's same-meaning label becomes and stays true, to end of turn, divided by
  the time from the first partial to end of turn) is lower in Hindi.
- Secondary: late linguistic flip within the last 1 s of speech; within the last quarter of the turn;
  the word-count version (<= 2 words) is reported but not used for conclusions, because multi-word Hindi
  verb groups make word counts unfair across languages.

## Analysis
- Effect = Hindi minus English, 95% CI from a cluster bootstrap over speakers within each language
  (1,000 resamples, seed 13). A hypothesis is supported if the CI excludes 0 in the predicted direction.
- No other metric will be promoted to "primary" after seeing the data. Null or reversed results are reported
  as such.
- Robustness: H1/H2 recomputed after correcting for judge error measured in the human audit, and on the
  open-judge sample.

## Known limitations (stated in advance)
- Different corpora per language (domain, recording conditions, turn length); headroom is normalised by turn
  length but not otherwise matched.
- English uses the caller side only (SpokenWOZ agents are a small recurring pool); Hindi rows include both
  conversation parties (roles not annotated).
- Prefix re-decoding approximates streaming ASR and likely overstates last-word revisions in the ASR condition.
