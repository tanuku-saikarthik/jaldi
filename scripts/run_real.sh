#!/usr/bin/env bash
# One-shot real-speech run on a single A100 (Colab or your own box). Needs network access to Hugging Face.
#
#   export HF_TOKEN=hf_...            # read token; accept the IndicVoices terms on its HF page first
#   export EN_ARGS="--source spokenwoz-hf"   # audio streams from HF; annotations (data.json, ~246 MB) fetched from ssz1111/SpokenWOZ-Train-Text
#   bash scripts/run_real.sh 1500     # turns per language bucket (default 1500)
#
# Two virtualenvs because whisper/IndicConformer and vLLM want different transformers versions.
# Outputs: data/real/ (wavs, manifest, partials, labels, ignored by git) and results/real/*.json (commit these).
set -euo pipefail
N="${1:-1500}"
DATA="${DATA:-data/real}"
RES="${RES:-results/real}"
: "${HF_TOKEN:?set HF_TOKEN (read token) and accept the IndicVoices terms first}"
: "${EN_ARGS:?set EN_ARGS, e.g. --source spokenwoz --path DIR  (or --source custom-hf --dataset ... --lang en)}"
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
J="python -m jaldi.cli --data-dir $DATA --results-dir $RES"
mkdir -p "$DATA" "$RES"

echo "== env A: prepare + partials"
python -m venv .venv-asr && . .venv-asr/bin/activate
pip -q install -e ".[gpu]"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
$J real-prepare --source indicvoices-hi --per-lang "$N" --channel-8k ${HI_TASKS:+--tasks $HI_TASKS}
# shellcheck disable=SC2086
$J real-prepare $EN_ARGS --per-lang "$N" --channel-8k --append
$J real-partials ${ASR_HI:+--asr-hi $ASR_HI}
deactivate

echo "== env B: judge + features + models + simulation"
python -m venv .venv-llm && . .venv-llm/bin/activate
pip -q install -e ".[gpu,labels]"
$J real-label --judge llm --llm-model "${LLM:-Qwen/Qwen2.5-7B-Instruct}"
$J real-audit --n 60
$J features
$J train
$J simulate
deactivate
echo "done. Commit $RES/*.json; fill $DATA/judge_audit.csv (human_relation) and run: $J real-audit --score $DATA/judge_audit.csv"
