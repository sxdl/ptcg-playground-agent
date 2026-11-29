#!/usr/bin/env bash
# One-shot server setup (WSL/Linux) for ptcg-ag.
set -e
cd ~/ptcg-playground-agent
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 --allow-existing
uv pip install numpy
# CUDA 12.4 wheels (4090/4060Ti). For CPU-only testing: uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "server setup done"
