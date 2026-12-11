#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" learning_curve.py doctor "$@"
"$PYTHON" learning_curve.py verify-data "$@"
"$PYTHON" learning_curve.py smoke "$@"
"$PYTHON" learning_curve.py first-pass "$@"
