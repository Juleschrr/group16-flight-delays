#!/bin/bash
# Victor: installs AutoGluon in a local venv and runs compare_models_victor.py
cd "$(dirname "$0")"
exec > >(tee run_log.txt) 2>&1
echo "START $(date)"
PY=""
for c in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 python3; do
  if command -v $c >/dev/null 2>&1; then
    v=$($c -c 'import sys;print(sys.version_info[1])')
    if [ "$v" -ge 9 ] && [ "$v" -le 12 ]; then PY=$c; break; fi
  fi
done
if [ -z "$PY" ] && command -v brew >/dev/null 2>&1; then
  echo "no python 3.9-3.12 -> brew install python@3.12"; brew install python@3.12 && PY=$(brew --prefix)/bin/python3.12
fi
if [ -z "$PY" ]; then echo "ERROR: need Python 3.9-3.12"; echo "FAILED"; exit 1; fi
echo "python: $PY ($($PY --version))"
if command -v brew >/dev/null 2>&1; then brew list libomp >/dev/null 2>&1 || brew install libomp; else echo "no brew: libomp not installed (xgboost/lightgbm may fail)"; fi
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q "autogluon.tabular[lightgbm,catboost,xgboost]" pyarrow matplotlib scikit-learn || { echo "FAILED pip"; exit 1; }
python -c "import autogluon.tabular, xgboost, lightgbm, catboost; print('imports ok')"
caffeinate -i python compare_models_victor.py
echo "END $(date)"
