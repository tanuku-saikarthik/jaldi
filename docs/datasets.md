# Real-speech datasets for Jaldi

Findings from a web check on 2026-12-05 (pages read, not recalled). Items marked *unverified* were not
confirmed and must be checked on the first run. Licences change; re-read each page before release.

## Pick

| Role | Dataset | Why | Catch |
|---|---|---|---|
| Hindi + Hinglish | `ai4bharat/IndicVoices`, config `hindi` | Real speech, speaker ids, CC BY 4.0. Includes customer-care role plays (ride-hailing, food delivery), voice-assistant commands and phone conversations | Gated (accept terms, HF token). Rows are transcript segments, not speaker turns. HF sample rate and the exact `scenario` strings are *unverified* |
| English | SpokenWOZ | Real human-human task-oriented phone dialogue, 249 h, per-word begin/end times + `channel_id`, so turns come from the data | CC BY-NC 4.0. Not on HF as far as checked: download from spokenwoz.github.io. Audio sample rate and speaker ids *unverified* (the loader keys speakers on dialogue + channel) |
| Optional second English | `ai4bharat/Svarah` (Indian-accented English) | Same team and similar use cases as IndicVoices | No `speaker_id` column on HF, so it cannot give speaker-disjoint splits as is |
| Own recordings | `real-prepare --source local` | Fixes the domain/speaker mismatch; the only way to get the same speakers in Hindi and English | Needs people. ~50-100 turns is enough to be a reported secondary test set |

Not usable: pipecat `smart-turn-data-v3.2-train` (the Hindi rows seen were synthetic, Chirp3, `spoken_text` null),
CoMuMDR (audio not released), MUCS 2021 (lectures, not task-oriented), `adimyth/indic-smart-turn-data`
(real IndicVoices-derived 8 s clips with turn-end labels, 11 Indic languages, **no English**; useful as a
cross-check on turn-end behaviour, not as the main corpus).

## SpokenWOZ without downloading anything by hand

Two HF repos, both by `ssz1111` (no licence on the HF pages; the original is CC BY-NC 4.0):

- `SpokenWOZ-Train-Audio`: whole-dialogue audio only. A real row has columns `wav` (AudioDecoder) and
  `__key__` (`audio_5700_train_dev/MUL0003`). No transcript, timestamps or channels.
- `SpokenWOZ-Train-Text`: `data.json` (246 MB), `ontology.json`, `valListFile.json` and a `db/` folder.
  `load_dataset` on this repo returns **database rows** (train timetables), not dialogues, so the adapter
  downloads `data.json` directly instead. Per its card the layout is
  `{dialogue_id: {log: {turn_id: {words: [{word, begin_time, end_time, channel_id, word_index}]}}}}`;
  the word key is written as a template there, and key names / time format are verified only against the card.

`--source spokenwoz-hf` joins the two on the dialogue id. The user channel is guessed as the majority channel
in even-numbered turns; check it on the first run (listen to a few clips). The card says the test set is not
released, so only train+dev (5,700 dialogues) are available.

## The confound to report, not hide

Hindi (IndicVoices) and English (SpokenWOZ) differ in domain, speakers and channel. Mitigations, all in code:

1. Channel: everything is band-limited to 8 kHz (`--channel-8k`).
2. Domain: restrict IndicVoices to booking-like tasks (`--tasks`, names from the dataset card such as
   "Swiggy Prompts", "Ola/Uber Prompts"), compare against SpokenWOZ restaurant/taxi.
3. Report read vs spontaneous separately if the metadata allows.
4. The matched-speaker comparison needs your own recordings (stretch set).

A language gap that survives 1-3 is suggestive; only the matched set can make it a causal claim about word order.

## Loader facts (from the dataset pages)

- IndicVoices: `load_dataset("ai4bharat/IndicVoices", "hindi", split="valid"|"train", streaming=True)`;
  columns `audio_filepath, text, duration, lang, verbatim, normalized, speaker_id, scenario, task_name, ...`.
- SpokenWOZ: one wav per dialogue (e.g. `MUL0032.wav`), json log with `words[*].begin_time / end_time /
  channel_id`. The adapter `spokenwoz_turns` guesses key names where the page was silent (tested on a fixture only).

## Licences and release

IndicVoices is CC BY 4.0, so derived labels can be released with attribution. SpokenWOZ is NC: release only
turn ids, timestamps and our labels, not audio. Hinglish tagging is a transcript heuristic
(`real/sources.py::tag_hindi_lang`), reported as such.
