#!/usr/bin/env bash
# Everything CI's "tests" job runs, in the same order, so a green run here means a
# green run there.  The security lint (ruff --select S) is a SEPARATE command from
# the ordinary lint and runs before the tests: a commit once failed every job on
# every platform on S112 alone, with no test ever executed, because only the first
# command had been run locally.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-$([ -x ./.venv/bin/python ] && echo ./.venv/bin/python || echo python3)}"

echo "== lint"
"$PY" -m ruff check qwm tests scripts

echo "== security lint"
"$PY" -m ruff check --select S qwm

echo "== tests with coverage"
"$PY" -m pytest --cov=qwm --cov-fail-under=85 -q

echo "== reported numbers still match the results files"
"$PY" scripts/check_reported_numbers.py

echo "== wheel contains the web assets"
if "$PY" -c "import setuptools" 2>/dev/null; then
  rm -rf _ci/dist
  "$PY" -m pip wheel . --no-deps --no-build-isolation -w _ci/dist >/dev/null
  "$PY" -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('_ci/dist/*.whl')[0]); assert 'qwm/web/static/index.html' in z.namelist(), 'missing web assets'"
else
  echo "   skipped: this interpreter has no setuptools, which --no-build-isolation needs."
  echo "   CI always runs it; install setuptools here to check it locally too."
  SKIPPED=1
fi

echo
if [ "${SKIPPED:-0}" = "1" ]; then
  echo "CI's lint and test checks passed; the wheel check was skipped (see above)."
else
  echo "All of CI's checks passed."
fi
