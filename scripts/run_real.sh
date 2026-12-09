#!/usr/bin/env bash
# One-shot real-speech run on a single A100 (Colab or your own box). Needs network access to Hugging Face.
#
#   export HF_TOKEN=hf_...            # read token; accept the IndicVoices terms on its HF page first
#   export EN_ARGS="--source spokenwoz-hf"   # audio streams from HF; annotations (data.json, ~246 MB) fetched from ssz1111/SpokenWOZ-Train-Text
#   bash scripts/run_real.sh 1500     # turns per language bucket (default 1500)
#   SKIP_HI=1 bash scripts/run_real.sh 150   # English only, to test while IndicVoices access is pending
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
export TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore ORT_LOG_SEVERITY_LEVEL=3  # hide library noise; real errors still print
J="python -m jaldi.cli --data-dir $DATA --results-dir $RES"
mkdir -p "$DATA" "$RES"

# uv builds the venvs (Colab has no python3-venv) and pins Python 3.11, which vLLM supports.
pip -q install uv
unset UV_SYSTEM_PYTHON   # Colab sets it, which makes uv install into the system Python instead of the venv
mkenv() {  # reuse an existing venv (re-runs), else create; set -e does not cover && chains, so check each step
  [ -x "$1/bin/python" ] || uv venv --python 3.11 "$1" || exit 1
  . "$1/bin/activate" || exit 1
  uv pip install --python "$1/bin/python" -q -e "$2" || exit 1
}

echo "== env A: prepare + partials"
mkenv .venv-asr ".[gpu]"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
if [ -z "${SKIP_HI:-}" ]; then   # SKIP_HI=1 tests the English path while IndicVoices access is pending
  $J real-prepare --source indicvoices-hi --per-lang "$N" --channel-8k ${HI_TASKS:+--tasks $HI_TASKS}
fi
# shellcheck disable=SC2086
$J real-prepare $EN_ARGS --per-lang "$N" --channel-8k --append
$J real-partials ${ASR_HI:+--asr-hi $ASR_HI}
deactivate

echo "== env B: judge + features + models + simulation"
mkenv .venv-llm ".[gpu,labels]"
$J real-label --judge llm --llm-model "${LLM:-Qwen/Qwen2.5-7B-Instruct}"
$J real-audit --n 60
# Models need speakers in train, val and test. A small smoke run (few dialogues) can miss a split by chance.
if python -c "import json,sys; s={json.loads(l)['split'] for l in open('$DATA/manifest.jsonl')}; sys.exit(0 if {'train','val','test'}<=s else 1)"; then
  $J features
  $J train
  $J simulate
else
  echo "== skipping features/train/simulate: manifest lacks a train/val/test split (too few speakers). M1 + audit are done; use a larger N."
fi
deactivate
echo "done. Commit $RES/*.json; fill $DATA/judge_audit.csv (human_relation) and run: $J real-audit --score $DATA/judge_audit.csv"
