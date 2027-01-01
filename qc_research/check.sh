#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/workspaces/default/.venv-rhf/bin/python"
cd "$(dirname "$0")"
"$py" -B -c 'import json,numpy,scipy; a=json.load(open("tasks.json")); assert len({x["slug"] for x in a})==70'
if [ "$#" -gt 0 ]; then
  test -d "$1"
  "$py" -B -m unittest discover -s "$1" -p 'test_*.py'
else
  (cd fixtures/gw && "$py" -B -m unittest test_gw)
  for d in */; do
    if [ "$d" != fixtures/ ] && compgen -G "$d/test_*.py" >/dev/null; then
      "$py" -B -m unittest discover -s "$d" -p 'test_*.py'
    fi
  done
fi
