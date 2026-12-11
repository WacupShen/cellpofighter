#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.11 recommended; 3.10+ required"'
if [[ ! -x .venv/bin/python ]]; then "$PYTHON" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url "$TORCH_INDEX"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip freeze > environment_installed.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available()'
echo 'Setup complete. Run .venv/bin/python learning_curve.py doctor'
