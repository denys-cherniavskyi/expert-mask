#!/bin/bash
# Environments for scripts/v09_rented.sh on a rented Linux machine with an NVIDIA GPU (Vast; Ubuntu 22.04 or later,
# CUDA 12 driver). Run from the repository copied there (rsync; contrib-omlx/ next to it holds oMLX at 526c9c78):
#   bash scripts/rented_setup.sh
# Two environments, as on the Mac: .venv with this repository's pins (MLX 0.32.4 with the CUDA backend of the machine's
# CUDA major version instead of Metal) and .venv-omlx with oMLX's (MLX 0.32.5, mlx-lm at oMLX's pinned commit, transformers 5.22.2), oMLX itself
# installed without its server and audio/vision extras, which oq.py does not need. Then the tiny check of the whole
# path (scripts/qwen_bf16_tiny_check.py), a few minutes; the long run starts only if it passes.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
$PYTHON -c "import sys; assert sys.version_info >= (3, 10), sys.version"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -g | head -2
df -h . | tail -1

# MLX's CUDA backend compiles its kernels at run time against the machine's CUDA headers, so its wheel must match the
# installed CUDA major version (a CUDA 12 wheel fails on CUDA 13.2 headers: cuda_fp4.hpp does not parse).
CUDA_MAJOR=$( (nvcc --version 2>/dev/null || /usr/local/cuda/bin/nvcc --version 2>/dev/null) | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
CUDA_MAJOR=${CUDA_MAJOR:-12}
echo "CUDA $CUDA_MAJOR: mlx[cuda$CUDA_MAJOR]"

[ -d .venv ] || $PYTHON -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip uninstall -q -y mlx-cuda-12 mlx-cuda-13 2>/dev/null || true
.venv/bin/pip install -q "mlx[cuda$CUDA_MAJOR]==0.32.4" mlx-lm==0.32.2 transformers==5.24.0 huggingface_hub==2.4.0 numpy==2.5.5 \
    safetensors==0.8.0 sympy==1.14.0 pyyaml jinja2 pytest
# The CUDA 13 runtime wheel (13.5.37, 2.12.2026) ships mma.h without the crt/ headers it includes; MLX's JIT then fails on
# 8-bit quantized matmuls (oQ's attention, scripts/kl_mask_bf16.py). nvidia-cuda-crt at the runtime's version adds them.
crt() { [ "$CUDA_MAJOR" -ge 13 ] && "$1" -m pip install -q --no-deps "nvidia-cuda-crt==$("$1" -m pip show nvidia-cuda-runtime | sed -n 's/^Version: //p')" || true; }
crt .venv/bin/python
.venv/bin/python -c "import mlx.core as mx; print('ours: mlx', mx.__version__, mx.default_device()); print(mx.ones((2, 2)).sum().item())"

[ -d .venv-omlx ] || $PYTHON -m venv .venv-omlx
.venv-omlx/bin/pip install -q --upgrade pip
.venv-omlx/bin/pip uninstall -q -y mlx-cuda-12 mlx-cuda-13 2>/dev/null || true
.venv-omlx/bin/pip install -q "mlx[cuda$CUDA_MAJOR]==0.32.5" \
    "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d" \
    transformers==5.22.2 tokenizers==0.23.3 huggingface_hub==2.4.0 numpy==2.3.5 safetensors==0.8.0 psutil pyyaml regex jinja2
.venv-omlx/bin/pip install -q --no-deps -e ../contrib-omlx
# oq.py imports oMLX's model patches, which import mlx-vlm (at oMLX's pinned commit), requests and Pillow; without them
# its optional names stay undefined and quantize_oq_streaming fails (NameError: inkling2_layout).
.venv-omlx/bin/pip install -q --no-deps "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm@36494b42c7676081aa3c14878b3175b90c2fedf4"
.venv-omlx/bin/pip install -q requests pillow
crt .venv-omlx/bin/python
.venv-omlx/bin/python -c "import mlx.core as mx, omlx.oq as oq; assert oq.HAS_MLX, 'oMLX imports failed'; print('oMLX: mlx', mx.__version__, mx.default_device())"

# MLX_CACHE_LIMIT_GB, when set, caps MLX's buffer cache in every process of both environments (two jobs on one GPU).
for v in .venv .venv-omlx; do
    sp=$($v/bin/python -c 'import site; print(site.getsitepackages()[0])')
    cp scripts/rented_mlx_cache_limit.py "$sp/_mlx_cache_limit.py" && echo "import _mlx_cache_limit" > "$sp/_mlx_cache_limit.pth"
done

# The tiny check needs a Qwen tokenizer: the recorded 4-bit source's (its tokenizer files only, no weights).
TOK=$(.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit', revision='e9675aa3ca5f900ccef55267914466d55ab325fa', allow_patterns=['*.json', '*.jinja', '*.txt']))" | tail -1)
rm -rf /tmp/qwen_tiny_check
OMLX_PY=$PWD/.venv-omlx/bin/python .venv/bin/python scripts/qwen_bf16_tiny_check.py --tokenizer "$TOK" --work /tmp/qwen_tiny_check \
    | tee runs/2026-12-01_qwen_bf16_tiny_check_rented.txt
