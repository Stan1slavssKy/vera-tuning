#!/bin/bash
# On a Linux machine with NVIDIA GPUs: from a fresh clone to the q4_k_m GGUF the phone loads, one command.
#
#   train/run.sh                         # everything: setup, data, training, GGUF
#   SMOKE=1 train/run.sh                 # the whole chain in minutes (the 16 longest examples, 4 updates): memory, speed, GGUF
#   STEP=train train/run.sh              # one step: setup | data | train | gguf (train goes on from its last checkpoint)
#   NAME=lr2 train/run.sh --lr 2e-5      # extra flags go to train/train.py
#
# Uses every GPU it sees (CUDA_VISIBLE_DEVICES to choose), one process each, still 16 examples an update in all. Needs
# python3 >= 3.10, git, cmake and a C++ compiler (for llama-quantize). The base model comes from the Hugging Face hub on the
# first run (MODEL, ~1 GB). Everything goes to runs/$NAME/ (git-ignored): prep/ (train/prepare.py), the checkpoints,
# final/, summary.json, train.log, model-f16.gguf, model-q4_k_m.gguf; llama.cpp to runs/llama.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-0.5B-Instruct}
MAX_LEN=${MAX_LEN:-16384}
STEP=${STEP:-all}
SMOKE=${SMOKE:-}
NAME=${NAME:-$([ -n "$SMOKE" ] && echo smoke || echo sft-v1)}
OUT=runs/$NAME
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
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB, bf16 {torch.cuda.is_bf16_supported()}')
EOF
  if [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
    [ -f "$LLAMA/convert_hf_to_gguf.py" ] || git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
    cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
    cmake --build "$LLAMA/build" --target llama-quantize -j "$(nproc)" >/dev/null
  fi
fi

if step data; then
  for s in train validation test; do [ -f data/v1/$s.jsonl ] || gunzip -k data/v1/$s.jsonl.gz; done
  [ -f "$OUT/prep/lengths.json" ] || $PY train/prepare.py --model "$MODEL" --data data/v1 --out "$OUT/prep" --max-len "$MAX_LEN"
fi

if step train; then
  GPUS=$($PY -c 'import torch; print(torch.cuda.device_count())')
  FLAGS=(--model "$MODEL" --prep "$OUT/prep" --out "$OUT" --max-len "$MAX_LEN")
  [ -z "$SMOKE" ] || FLAGS+=(--limit 16 --longest --max-steps 4)
  if [ "$GPUS" -gt 1 ]; then
    LAUNCH=($PY -m torch.distributed.run --standalone --nproc_per_node "$GPUS")
  else
    LAUNCH=($PY)
  fi
  mkdir -p "$OUT"
  "${LAUNCH[@]}" train/train.py "${FLAGS[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
fi

if step gguf; then
  PYTHONPATH=$LLAMA/gguf-py $PY "$LLAMA/convert_hf_to_gguf.py" "$OUT/final" --outtype f16 --outfile "$OUT/model-f16.gguf"
  "$LLAMA/build/bin/llama-quantize" "$OUT/model-f16.gguf" "$OUT/model-q4_k_m.gguf" q4_k_m
  ls -la "$OUT"/*.gguf
  echo "Done: $OUT/model-q4_k_m.gguf"
fi
