#!/usr/bin/env bash
# DAY 2: no OpenAI calls. Policy models + simulation from the saved labels, then the summary.
# After the blind audit is filled in, score it with:  AUDIT=1 bash scripts/day2.sh
set -euo pipefail
: "${DATA:?}"; : "${RES:?}"
pip -q install uv
unset UV_SYSTEM_PYTHON
[ -x .venv-asr/bin/python ] || uv venv --python 3.11 .venv-asr
uv pip install --python .venv-asr/bin/python -q -e ".[gpu,judge]"
J=".venv-asr/bin/python -m jaldi.cli --data-dir $DATA --results-dir $RES"
$J real-status
if [ -n "${AUDIT:-}" ]; then
  [ -f "$DATA/judge_audit_oracle.csv" ] && $J real-audit --tag oracle --score "$DATA/judge_audit_oracle.csv"
  [ -f "$DATA/judge_audit.csv" ] && $J real-audit --score "$DATA/judge_audit.csv"
fi
{ $J features && $J train && $J simulate; } || echo "== models step failed; paste the error"
$J real-summary
