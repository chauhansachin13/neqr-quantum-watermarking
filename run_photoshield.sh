#!/bin/sh
# PhotoShield for macOS and Linux: run this file (on a Mac, double-click run_photoshield.command).
# The first run sets everything up (a few minutes); later runs start at once.
set -e
cd "$(dirname "$0")"

PY=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ and run this file again."
  exit 1
fi

if [ ! -x .venv/bin/qwm ]; then
  echo "Setting up PhotoShield. This happens once and takes a few minutes ..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip --quiet
  .venv/bin/python -m pip install -e .
fi

if [ -n "$PHOTOSHIELD_CHECK" ]; then
  .venv/bin/qwm demo
  echo "PhotoShield is installed correctly."
  exit 0
fi

echo
echo "Starting PhotoShield. Your browser opens by itself. Press Ctrl+C to stop the app."
exec .venv/bin/qwm ui
