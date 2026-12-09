#!/usr/bin/env bash
# One-shot real-speech run on one GPU (Colab L4/A100 or your own box). Needs network access to Hugging Face.
#
#   export HF_TOKEN=hf_...                    # read token; accept the IndicVoices terms on its HF page first
#   export EN_ARGS="--source spokenwoz-hf"    # English: SpokenWOZ audio streamed from HF
#   export OPENAI_API_KEY=sk-...              # main judge (GPT); without it the run stops after the cost count
#   export JUDGE_MODEL=<exact GPT model id>   # the same judge is used for every language
#   bash scripts/run_real.sh 1500             # turns per language bucket (default 1500)
#
# Optional:
#   SKIP_HI=1          English only (while IndicVoices access is pending)
#   FROM=label         resume: prepare | partials | label | audit | models  (reuses files in $DATA)
#   CONDITIONS="asr stable oracle"   which partial conditions to judge (default: all three)
#     asr    = Whisper on growing audio prefixes (realistic)
#     stable = asr minus the still-unstable last word (what production systems do)
#     oracle = reference words timed by CTC forced alignment, no ASR (the clean language test)
#   OPEN_JUDGE=...     open second judge for the robustness sample (default Qwen/Qwen2.5-7B-Instruct)
#   ROBUST_N=600       size of the robustness sample (all conflicts + random others)
#   SKIP_MODELS=1      skip features / policy models / simulation
#   ASR_HI=indicconformer   Hindi ASR engine for partials
# Outputs: $DATA (wavs, manifest, partials, labels, judge cache; not in git) and $RES/*.json (commit these).
set -euo pipefail
N="${1:-1500}"
DATA="${DATA:-data/real}"
RES="${RES:-results/real}"
FROM="${FROM:-prepare}"
export TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore ORT_LOG_SEVERITY_LEVEL=3  # hide library noise
J="python -m jaldi.cli --data-dir $DATA --results-dir $RES"
mkdir -p "$DATA" "$RES"
step() { case "$FROM" in prepare) return 0;; partials) [ "$1" != prepare ];; label) [[ "$1" =~ ^(label|audit|models)$ ]];;
         audit) [[ "$1" =~ ^(audit|models)$ ]];; models) [ "$1" = models ];; *) echo "bad FROM=$FROM"; exit 1;; esac; }

# uv builds the venv (Colab has no python3-venv) and pins Python 3.11.
pip -q install uv
unset UV_SYSTEM_PYTHON   # Colab sets it, which makes uv install into the system Python instead of the venv
mkenv() {  # reuse an existing venv (re-runs), else create; set -e does not cover && chains, so check each step
  [ -x "$1/bin/python" ] || uv venv --python 3.11 "$1" || exit 1
  . "$1/bin/activate" || exit 1
  uv pip install --python "$1/bin/python" -q -e "$2" || exit 1
}
mkenv .venv-asr ".[gpu,judge]"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

if step prepare; then
  : "${HF_TOKEN:?set HF_TOKEN (read token) and accept the IndicVoices terms first}"
  : "${EN_ARGS:?set EN_ARGS, e.g. --source spokenwoz-hf}"
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
  echo "== prepare"
  if [ -z "${SKIP_HI:-}" ]; then
    $J real-prepare --source indicvoices-hi --per-lang "$N" --channel-8k ${HI_TASKS:+--tasks $HI_TASKS}
    # shellcheck disable=SC2086
    $J real-prepare $EN_ARGS --per-lang "$N" --channel-8k --append
  else
    # shellcheck disable=SC2086
    $J real-prepare $EN_ARGS --per-lang "$N" --channel-8k
  fi
  $J real-peek --n 8   # eyeball: are rows complete turns?
fi

if step partials; then
  echo "== partials (Whisper on growing audio prefixes)"
  $J real-partials ${ASR_HI:+--asr-hi $ASR_HI}
fi
CONDITIONS="${CONDITIONS:-asr stable oracle}"
if step label; then   # derived partial conditions are cheap; rebuilt on every label run
  [[ " $CONDITIONS " == *" stable "* ]] && { echo "== stable partials"; $J real-stable; }
  [[ " $CONDITIONS " == *" oracle "* ]] && { echo "== oracle partials (forced alignment)"; $J real-oracle; }
fi

if step label; then
  for c in $CONDITIONS; do
    echo "== judge dry run [$c] (counts calls, no API use)"
    $J real-label --judge count --partials "$c"
  done
  if [ -z "${OPENAI_API_KEY:-}" ] || [ -z "${JUDGE_MODEL:-}" ]; then
    echo "== stopping: set OPENAI_API_KEY and JUDGE_MODEL, then re-run with FROM=label"; exit 0
  fi
  echo "== completeness check of reference turns (drops cut-off segments, same rule for every language)"
  $J real-complete --llm-model "$JUDGE_MODEL"
  for c in $CONDITIONS; do
    echo "== judge [$c]: $JUDGE_MODEL (all languages)"
    $J real-label --judge openai --llm-model "$JUDGE_MODEL" --partials "$c"
  done
  if [[ " $CONDITIONS " == *" oracle "* ]]; then
    echo "== judge robustness on an oracle sample: GPT asked again + open model ${OPEN_JUDGE:-Qwen/Qwen2.5-7B-Instruct}"
    $J real-robust --tag oracle --n "${ROBUST_N:-600}" --llm-model "$JUDGE_MODEL" \
       --open-model "${OPEN_JUDGE:-Qwen/Qwen2.5-7B-Instruct}" || echo "== robustness step failed (non-fatal)"
  fi
fi

if step audit; then
  echo "== blind audit sheets (oracle = the hypothesis test; asr = the realistic condition)"
  [[ " $CONDITIONS " == *" oracle "* ]] && $J real-audit --tag oracle --n 100
  [[ " $CONDITIONS " == *" asr "* ]] && $J real-audit --n 50
fi

if step models && [ -z "${SKIP_MODELS:-}" ]; then
  # Models need speakers in train, val and test. A small smoke run (few dialogues) can miss a split by chance.
  if python -c "import json,sys; s={json.loads(l)['split'] for l in open('$DATA/manifest.jsonl')}; sys.exit(0 if {'train','val','test'}<=s else 1)"; then
    echo "== features / models / simulation"
    { $J features && $J train && $J simulate; } || echo "== models step failed (non-fatal); results above are saved"
  else
    echo "== skipping models: manifest lacks a train/val/test split (too few speakers). Use a larger N."
  fi
fi
echo "== summary"
$J real-summary || true
deactivate
echo "done. Results in $RES. Label $DATA/judge_audit.csv blind, then: $J real-audit --score $DATA/judge_audit.csv"
