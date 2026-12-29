#!/bin/bash
# Installs what a stage needs on Kaggle (Python 3.13, 2x T4). Usage: bash kaggle/setup.sh gen|retrieve|e2e
set -x
pip install -q pandas pyarrow regex tabulate "sentence-transformers>=3.4" 2>&1 | tail -3
if [ "$1" != "retrieve" ]; then
  pip install -q "vllm==0.11.0" "transformers>=4.56,<5" 2>&1 | tail -3   # vLLM 0.11 breaks on transformers 5
fi
python - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_capability() if torch.cuda.is_available() else None)
import transformers; print("transformers", transformers.__version__)
try:
    import vllm; print("vllm", vllm.__version__)
except Exception as e: print("no vllm:", e)
PY
