#!/usr/bin/env bash
# DAY 1: everything that needs the GPU or OpenAI, saved to Drive. Safe to re-run: finished work is reused
# (Whisper progress is saved per turn, every judge reply is cached), so a re-run only does what is missing.
#
#   bash scripts/day1.sh            # full run, 1500 turns per language
#   FROM=label bash scripts/day1.sh # resume after a disconnect once Whisper has finished
set -euo pipefail
N="${N:-1500}"
: "${DATA:?set DATA (a Drive folder)}"; : "${RES:?set RES (a Drive folder)}"
: "${OPENAI_API_KEY:?}"; : "${JUDGE_MODEL:?}"; : "${HF_TOKEN:?}"; : "${EN_ARGS:?}"
export SKIP_MODELS=1     # policy models / simulation are day 2 (CPU, no API)
bash scripts/run_real.sh "$N"
.venv-asr/bin/python -m jaldi.cli --data-dir "$DATA" --results-dir "$RES" real-status
