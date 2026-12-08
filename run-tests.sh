#!/usr/bin/env bash
# Run the test suite: one worker per core when pytest-xdist is installed
# (~9s), serially when it is not (~28s) -- never a hard error, so a fresh
# checkout without the dev requirements still tests.
#
#   ./run-tests.sh                 # whole suite
#   ./run-tests.sh -k capacity     # any pytest argument passes through
#   TEST_JOBS=4 ./run-tests.sh     # cap the worker count
#   PYTHON=/path/to/python ./run-tests.sh
set -uo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-}
if [ -z "$PY" ]; then
    for cand in .venv/bin/python "$(command -v python3 || true)"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then PY=$cand; break; fi
    done
fi
if [ -z "$PY" ]; then
    echo "run-tests: no python found (set PYTHON=/path/to/python)" >&2
    exit 2
fi

if ! "$PY" -c "import pytest" >/dev/null 2>&1; then
    echo "run-tests: $PY 里没有 pytest（python3 -m pip install -r requirements.txt）" >&2
    exit 2
fi

ARGS=(tests -q -ra)
if "$PY" -c "import xdist" >/dev/null 2>&1; then
    ARGS+=(-n "${TEST_JOBS:-auto}")
else
    echo "run-tests: pytest-xdist 未安装（pip install -r requirements.txt），改串行" >&2
fi

exec "$PY" -m pytest "${ARGS[@]}" "$@"
