#!/bin/bash
# Run once on the Mac, in the playground folder: bash mac/setup.sh   (needs uv: brew install uv)
set -e
cd "$(dirname "$0")/.."
uv venv --python 3.10 venvs/timesfm3
uv pip install --python venvs/timesfm3/bin/python -r requirements-timesfm3.txt
venvs/timesfm3/bin/python - <<'P'
from pathlib import Path
f = Path("models.json"); s = f.read_text(); root = "/home/x-sgoel6/ba/tsfm-quantization/"
f.write_text(s.replace(root + "playground/", "").replace(root + "tsfm-evaluation/data/gift_eval/eval_data", "data"))
import torch; print("torch", torch.__version__, "| Mac GPU:", torch.backends.mps.is_available())
P
