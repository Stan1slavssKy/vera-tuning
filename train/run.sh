#!/bin/bash
# On a Linux machine with NVIDIA GPUs, from a fresh clone: the base model and the adapters the phone loads, one command.
#
#   DATA=data/v3 is the default: language alone (no refine, no repair), 8,192 tokens (its stats.json says max_len), so the
#   result is base-q4_k_m.gguf alone. DATA=data/v2 trains the base and its two adapters, at 16,384.
#   DATA=data/v4 trains all Qwen2.5-Coder-1.5B weights at 8,192 tokens, with train/qwen2.5-chat-template.jinja (the app's own
#   copy, byte for byte). WEIGHT_DECAY defaults to 0.01 and 0 is the control beside it: each value is its own run,
#   runs/v4/full/wd-<value>, with the prepared examples shared in runs/v4/full. docs/training.md, section 13.
#
#   SMOKE=1 train/run.sh        # FIRST: the whole chain in minutes (the 16 longest examples, 4 updates): memory, speed, GGUF
#   train/run.sh                # then everything: setup, data, language, refine, repair, gguf
#   STEP=refine train/run.sh    # one step: setup | data | language | refine | repair | gguf
#
# What is trained, and on what:
#   1. language  Qwen3.5-0.8B itself, every parameter, on data/v2/language. This is the base.
#   2. refine    a LoRA adapter (rank 16) over that base, on data/v2/refine. The base is not changed.
#   3. repair    a second LoRA adapter over the same base, on data/v2/repair. Not over refine.
# The sets are never mixed. On the phone the base is loaded once, and an adapter is switched on for a change (refine) or for what
# failed (repair); a new section, chat and texts use the base alone.
#
# Result, in runs/out (or runs/smoke-out):  base-q4_k_m.gguf (~530 MB), and refine-lora.gguf and repair-lora.gguf (~20 MB each) when
# DATA has those sets.
#
# The base that the adapters stand on is the last epoch of language; another: BASE=runs/language/epoch-2 STEP=refine train/run.sh, then
# the same BASE for repair and gguf (the adapters belong to the base they were trained on: a changed one needs both again).
# The epoch of an adapter that is taken is its last; another: REFINE=runs/refine/epoch-2 STEP=gguf train/run.sh
#
# Uses every GPU it sees (CUDA_VISIBLE_DEVICES to choose), one process each, still 16 examples an update in all. Needs python3 >= 3.10
# (with venv), git, cmake, a C++ compiler, ~40 GB of disk and a GPU with 24 GB (16 GB: MAX_LEN=8192, which leaves the longest examples
# out, every home-screen widget among them). The base model comes from the Hugging Face hub (REVISION, 1.7 GB), or MODEL=/a/local/copy. language goes on from its last
# checkpoint when started again; an adapter starts again unless SAVE_ADAPTER_TRAINING_STATE=1 (full checkpoints, more disk).
# LOSS_CHUNK_SIZE=128 opts into bounded answer projection memory; 0 (default) keeps the native loss. See docs/training.md.
# Flags after the command go to train/train.py of the one step given: STEP=language train/run.sh --lr 2e-5.
# FAST=1 installs optional optimized kernels; compatibility depends on the installed torch/CUDA build.
# LORA=16 is the adapters' rank.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/v3}
RUNS=runs
REPO=Qwen/Qwen3.5-0.8B
DEFAULT_REVISION=2fc06364715b967f1860aea9cf38778875588b17
TEMPLATE=train/qwen3.5-chat-template.jinja
V4=0
case "${DATA%/}" in
  data/v4|*/data/v4)
    V4=1
    REPO=Qwen/Qwen2.5-Coder-1.5B-Instruct
    DEFAULT_REVISION=2e1fd397ee46e1388853d2af2c993145b0f1098a
    TEMPLATE=train/qwen2.5-chat-template.jinja
    MAX_LEN=${MAX_LEN:-8192}
    [ "${LANGUAGE_LORA:-0}" = 0 ] || { echo 'v4 requires full fine-tuning, without LoRA' >&2; exit 2; }
    WEIGHT_DECAY=$(python3 - "${WEIGHT_DECAY:-0.01}" <<'EOF'
import math
import sys

try:
    value = float(sys.argv[1])
    if not math.isfinite(value) or value < 0:
        raise ValueError
except ValueError:
    raise SystemExit('WEIGHT_DECAY must be a finite nonnegative number')
print(repr(value or 0.0))
EOF
    )
    RUNS=runs/v4/full/wd-$WEIGHT_DECAY
    # The prepared examples do not depend on the decay: every wd-* run of this set renders them once, together.
    PREP=runs/v4/full
    export LOSS_CHUNK_SIZE=${LOSS_CHUNK_SIZE:-128}
    ;;
esac
REVISION=${REVISION:-$DEFAULT_REVISION}
PREP=${PREP:-$RUNS}
MAX_LEN=${MAX_LEN:-$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1] + "/stats.json")).get("max_len", 16384))' "$DATA" 2>/dev/null || echo 16384)}
# The adapters this set has a folder for: none in data/v3.
ADAPTERS=()
if [ "$V4" = 0 ]; then
  for name in refine repair; do [ ! -d "$DATA/$name" ] || ADAPTERS+=("$name"); done
fi
STEP=${STEP:-all}
SMOKE=${SMOKE:-}
LORA=${LORA:-16}
P=$([ -n "$SMOKE" ] && echo smoke- || true)
DEFAULT_MODEL=runs/base/${REPO##*/}
MODEL=${MODEL:-$DEFAULT_MODEL}
LLAMA=${LLAMA:-runs/llama.cpp}
LLAMA_TAG=b10358  # the llama.cpp release whose convert_hf_to_gguf.py made this repo's GGUF (as train/mac.sh)
PY=.venv/bin/python
OUT=$RUNS/${P}out
case "$STEP" in all|setup|data|language|refine|repair|gguf) ;; *) echo "STEP is one of: setup data language refine repair gguf (or all)" >&2; exit 2 ;; esac
[ "$STEP" != all ] || [ $# -eq 0 ] || { echo "extra flags go with one step: STEP=language|refine|repair train/run.sh ..." >&2; exit 2; }
step() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }

model_type() {
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1] + "/config.json"))["model_type"])' "$1"
}

require_qwen2() {
  [ "$(model_type "$1")" = qwen2 ] || { echo "v4 requires a local Qwen2.5 model: $1" >&2; exit 2; }
}

# The last epoch a set was trained to; its final weights when there is none (a run cut short of one).
last_of() {
  local d
  d=$(ls -d "$RUNS/$P$1"/epoch-* 2>/dev/null | sort -V | tail -1 || true)
  if [ -z "$d" ] && [ -d "$RUNS/$P$1/final" ]; then d=$RUNS/$P$1/final; fi
  [ -n "$d" ] || { echo "nothing in $RUNS/$P$1 yet: STEP=$1 train/run.sh first" >&2; exit 1; }
  echo "$d"
}

prepare_set() {
  $PY train/prepare.py --model "$2" --data "$DATA" --roles "$1" --out "$PREP/$P$1/prep" --max-len "$MAX_LEN" --template "$TEMPLATE"
}

# train_set NAME MODEL FLAG...
train_set() {
  local name=$1 model=$2
  shift 2
  local run=$RUNS/$P$name gpus flags launch
  prepare_set "$name" "$model"
  gpus=$($PY -c 'import torch; print(torch.cuda.device_count())')
  flags=(--model "$model" --prep "$PREP/$P$name/prep" --out "$run" --max-len "$MAX_LEN" --template "$TEMPLATE")
  if [ "$V4" = 1 ]; then
    [ "$gpus" -gt 0 ] || { echo 'No CUDA GPU found; use STEP=data to prepare without a GPU' >&2; exit 1; }
    flags+=(--weight-decay "$WEIGHT_DECAY")
  fi
  [ -z "$SMOKE" ] || flags+=(--limit 16 --longest --max-steps 4)
  if [ "$gpus" -gt 1 ]; then launch=($PY -m torch.distributed.run --standalone --nproc_per_node "$gpus"); else launch=($PY); fi
  mkdir -p "$run"
  "${launch[@]}" train/train.py "${flags[@]}" "$@" 2>&1 | tee -a "$run/train.log"
}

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
  if [ "$V4" = 0 ] && [ -n "${FAST:-}" ]; then
    # --no-deps: they must not bring another torch. A wrong build of them is caught by train.py's loss before training.
    $PY -m pip install -q --no-deps flash-linear-attention causal-conv1d || echo 'the optimized kernels did not install: the plain ones are used, slower'
  fi
  if [ "$MODEL" = "$DEFAULT_MODEL" ] && [ ! -f "$MODEL/config.json" ]; then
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
  if [ "$V4" = 1 ]; then require_qwen2 "$MODEL"; fi
  for name in language "${ADAPTERS[@]}"; do
    prepare_set "$name" "$MODEL"
  done
fi

if step language; then
  if [ "$V4" = 1 ]; then
    require_qwen2 "$MODEL"
    for flag in "$@"; do
      case "${flag%%=*}" in
        --lora|--model|--prep|--out|--max-len|--template)
          echo 'v4 trains all weights; use MODEL and MAX_LEN to configure preparation' >&2
          exit 2
          ;;
        --weight-decay)
          echo 'Use WEIGHT_DECAY for v4; each value has a separate run directory' >&2
          exit 2
          ;;
      esac
    done
  fi
  train_set language "$MODEL" "$@"
fi
for name in refine repair; do
  if step $name; then
    if [ "$V4" = 1 ] || [ ! -d "$DATA/$name" ]; then
      [ "$STEP" = all ] || { echo "$DATA has no $name set: nothing to train" >&2; exit 2; }
      continue
    fi
    base=${BASE:-$(last_of language)}
    train_set $name "$base" --lora "$LORA" "$@"
  fi
done

if step gguf; then
  base=${BASE:-$(last_of language)}
  conversion=()
  kind=$(model_type "$base")
  if [ "$V4" = 1 ] && [ "$kind" != qwen2 ]; then
    echo "v4 GGUF conversion requires a Qwen2.5 base: $base" >&2
    exit 2
  fi
  case "$kind" in qwen3_5|qwen3_5_text) conversion+=(--no-mtp) ;; esac
  adapters=()
  for name in "${ADAPTERS[@]}"; do
    case $name in
      refine) adapter=${REFINE:-$(last_of refine)} ;;
      repair) adapter=${REPAIR:-$(last_of repair)} ;;
    esac
    trained_on=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1] + "/adapter_config.json"))["base_model_name_or_path"])' "$adapter")
    [ "$trained_on" = "$(realpath "$base")" ] || { echo "$adapter was trained over $trained_on, not over $base" >&2; exit 1; }
    adapters+=("$adapter")
  done
  mkdir -p "$OUT"
  PYTHONPATH=$LLAMA/gguf-py $PY "$LLAMA/convert_hf_to_gguf.py" "$base" "${conversion[@]}" --outtype f16 --outfile "$OUT/base-f16.gguf"
  "$LLAMA/build/bin/llama-quantize" "$OUT/base-f16.gguf" "$OUT/base-q4_k_m.gguf" q4_k_m
  rm -f "$OUT/base-f16.gguf"
  for i in "${!ADAPTERS[@]}"; do
    PYTHONPATH=$LLAMA/gguf-py $PY "$LLAMA/convert_lora_to_gguf.py" "${adapters[i]}" --base "$base" --outtype f16 --outfile "$OUT/${ADAPTERS[i]}-lora.gguf"
  done
  ls -la "$OUT"/*.gguf
  echo "Done: $OUT -- base-q4_k_m.gguf${ADAPTERS[*]:+ and the adapters: ${ADAPTERS[*]}}"
fi
