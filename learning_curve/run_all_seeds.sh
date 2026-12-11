#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" learning_curve.py all-seeds "$@"
