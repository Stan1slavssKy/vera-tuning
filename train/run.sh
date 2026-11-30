#!/bin/bash
# On a Linux machine with NVIDIA GPUs: from a fresh clone to the q4_k_m GGUFs the phone loads, one command.
#
#   train/run.sh                         # everything: setup, data, training, a GGUF of each epoch
#   SMOKE=1 train/run.sh                 # the whole chain in minutes (the 16 longest examples, 4 updates): memory, speed, GGUF
#   STEP=train train/run.sh              # one step: setup | data | train | gguf (train goes on from its last checkpoint)
#   NAME=lr2 train/run.sh --lr 2e-5      # extra flags go to train/train.py
#   ROLES=language NAME=language train/run.sh        # one of the three sets alone (language, refine, repair)
#   FAST=1 train/run.sh                  # the optimized kernels of the model's linear attention too (not needed, not checked)
#
# Trains Qwen3.5-0.8B on data/v2 (language, refine, repair), every parameter of it, with the phone's chat template. Uses every GPU
# it sees (CUDA_VISIBLE_DEVICES to choose), one process each, still 16 examples an update in all. Needs python3 >= 3.10 (with venv),
# git, cmake, a C++ compiler, ~40 GB of disk and a GPU with 24 GB (16 GB: MAX_LEN=8192, which leaves the longest examples
# out). The base model comes from the Hugging Face hub (REVISION, 1.7 GB), or MODEL=/a/local/copy. Everything goes to runs/$NAME/
# (git-ignored): prep/, checkpoints/, epoch-1 .. epoch-N, summary.json, train.log, and epoch-N-q4_k_m.gguf.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=Qwen/Qwen3.5-0.8B
REVISION=2fc06364715b967f1860aea9cf38778875588b17
DATA=${DATA:-data/v2}
ROLES=${ROLES:-language,refine,repair}
MAX_LEN=${MAX_LEN:-16384}
STEP=${STEP:-all}
SMOKE=${SMOKE:-}
NAME=${NAME:-$([ -n "$SMOKE" ] && echo smoke || echo v2)}
OUT=runs/$NAME
MODEL=${MODEL:-runs/base/Qwen3.5-0.8B}
LLAMA=${LLAMA:-runs/llama.cpp}
LLAMA_TAG=b10358  # the llama.cpp release whose convert_hf_to_gguf.py made this repo's GGUF (as train/mac.sh)
PY=.venv/bin/python
step() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }

if step setup; then
  if [ ! -x $PY ]; then
    python3 -m venv .venv
    $PY -m pip install -q --upgrade pip
    $PY -m pip install -q -r train/requirements.txt
  fi
  $PY - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f'torch {torch.__version__} sees no GPU: install the CUDA build for this machine '
                     '(https://pytorch.org/get-started/locally/) into .venv, or check the driver (nvidia-smi)')
if not torch.cuda.is_bf16_supported():
    raise SystemExit('this GPU does not compute in bf16')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB')
EOF
  if [ -n "${FAST:-}" ]; then
    # --no-deps: they must not bring another torch. A wrong build of them is caught by train.py's loss before training.
    $PY -m pip install -q --no-deps flash-linear-attention causal-conv1d || echo 'the optimized kernels did not install: the plain ones are used, slower'
  fi
  if [ "$MODEL" = runs/base/Qwen3.5-0.8B ] && [ ! -f "$MODEL/config.json" ]; then
    $PY - "$REPO" "$REVISION" "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
EOF
  fi
  if [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
    [ -f "$LLAMA/convert_hf_to_gguf.py" ] || git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
    cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
    cmake --build "$LLAMA/build" --target llama-quantize -j "$(nproc)" >/dev/null
  fi
fi

if step data; then
  [ -f "$OUT/prep/lengths.json" ] || $PY train/prepare.py --model "$MODEL" --data "$DATA" --roles "$ROLES" --out "$OUT/prep" --max-len "$MAX_LEN"
fi

if step train; then
  GPUS=$($PY -c 'import torch; print(torch.cuda.device_count())')
  FLAGS=(--model "$MODEL" --prep "$OUT/prep" --out "$OUT" --max-len "$MAX_LEN")
  [ -z "$SMOKE" ] || FLAGS+=(--limit 16 --longest --max-steps 4)
  # The weights of the roles are given as positions among the three: one set alone has no share to set.
  case "$ROLES" in language,refine,repair) ;; *) FLAGS+=(--weights '') ;; esac
  if [ "$GPUS" -gt 1 ]; then
    LAUNCH=($PY -m torch.distributed.run --standalone --nproc_per_node "$GPUS")
  else
    LAUNCH=($PY)
  fi
  mkdir -p "$OUT"
  "${LAUNCH[@]}" train/train.py "${FLAGS[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
fi

if step gguf; then
  shopt -s nullglob
  DIRS=("$OUT"/epoch-*)
  [ "${#DIRS[@]}" -gt 0 ] || DIRS=("$OUT/final")
  for d in "${DIRS[@]}"; do
    b=$(basename "$d")
    PYTHONPATH=$LLAMA/gguf-py $PY "$LLAMA/convert_hf_to_gguf.py" "$d" --outtype f16 --outfile "$OUT/$b-f16.gguf"
    "$LLAMA/build/bin/llama-quantize" "$OUT/$b-f16.gguf" "$OUT/$b-q4_k_m.gguf" q4_k_m
    rm -f "$OUT/$b-f16.gguf"
  done
  ls -la "$OUT"/*-q4_k_m.gguf
  echo "Done: $OUT/*-q4_k_m.gguf -- one for each epoch; choose by how they answer (eval/run.js), not by the loss."
fi
