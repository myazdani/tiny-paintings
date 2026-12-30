#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ ! -x .venv/bin/python ]; then
  for py in python3.12 python3.11 python3.10 python3.13 python3; do
    if "$py" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,13)' 2>/dev/null; then
      "$py" -m venv .venv
      break
    fi
  done
fi
if [ ! -x .venv/bin/python ]; then echo "Install Python 3.12 (brew install python@3.12)"; exit 1; fi
if ! cmp -s requirements.txt .venv/installed; then
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed
fi
exec .venv/bin/python run.py "$@"
