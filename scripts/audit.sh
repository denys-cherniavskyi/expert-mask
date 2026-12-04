#!/bin/bash
# Every number of the paper traced (osaudit, tools/osaudit):
# 1. results/paper_numbers.json from the files the paper's src comments cite, through `osaudit run` (it records the
#    command, the inputs' sha256 and the commit), only when it is stale;
# 2. the [[numbers.derive]] entries of osaudit.toml from the paper's current lines (scripts/trace_numbers.py);
# 3. osaudit's checks: numbers, quotes, results, study, schema. The numbers left are printed for a person to trace or allow.
#   bash scripts/audit.sh            regenerate what is stale, then check
#   bash scripts/audit.sh --check    check only, change nothing
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$PWD/.venv/bin/python}
OSA=${OSAUDIT_PY:-/opt/homebrew/bin/python3.12}
SRC=$PWD/tools/osaudit
osaudit() { "$OSA" -I -c "import sys; sys.path.insert(0, sys.argv[1]); sys.argv = ['osaudit'] + sys.argv[2:]; from osaudit._cli import main; sys.exit(main())" "$SRC" "$@"; }
"$PY" -I scripts/check_bib.py  # the bibliography: cited works only, one format (exits 1 on a problem)
if [ "${1:-}" = --check ]; then
  osaudit all && osaudit results --inputs && echo "osaudit: clean"  # all: numbers, quotes, results, study, schema
  exit
fi
if ! osaudit results --inputs > /dev/null 2>&1 || [ ! -f results/paper_numbers.json ]; then
  INPUTS=$("$PY" -I -c "import importlib.util, sys; s = importlib.util.spec_from_file_location('pn', 'scripts/paper_numbers.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(' '.join('--input ' + p for p in m.inputs()))")
  mkdir -p results
  # `python` from the environment's folder, so the recorded command holds no local path
  PATH="$(dirname "$PY"):$PATH" osaudit run $INPUTS -o results/paper_numbers.json -- python -I scripts/paper_numbers.py
  echo "results/paper_numbers.json regenerated"
fi
"$OSA" -I scripts/trace_numbers.py --report
osaudit numbers > results/osaudit_numbers.txt 2>&1 || true
echo "osaudit numbers: $(grep -c 'numbers/' results/osaudit_numbers.txt) findings (results/osaudit_numbers.txt); by rule:"
grep -o 'numbers/[a-z-]*' results/osaudit_numbers.txt | sort | uniq -c
