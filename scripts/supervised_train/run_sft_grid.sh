#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env_profiles.sh"
supervised_sft_load_profile

RUN_GROUP=${RUN_GROUP:-sft}
TRAIN_FILE=${TRAIN_FILE:?Set TRAIN_FILE}
VAL_FILE=${VAL_FILE:-null}
LRS=${LRS:-"1e-4 3e-4 1e-3"}
EPOCHS_LIST=${EPOCHS_LIST:-"3 5 10"}
GRID_ROOT=${GRID_ROOT:-$OUT_ROOT/grids/${RUN_GROUP}_$(date +%Y%m%d_%H%M%S)}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
DROP_LAST=${DROP_LAST:-false}
MAX_LENGTH=${MAX_LENGTH:-22528}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:-after_each_epoch}
DRY_RUN=${DRY_RUN:-0}

mkdir -p "$GRID_ROOT"
{
  echo "RUN_GROUP=$RUN_GROUP"
  echo "TRAIN_FILE=$TRAIN_FILE"
  echo "VAL_FILE=$VAL_FILE"
  echo "LRS=$LRS"
  echo "EPOCHS_LIST=$EPOCHS_LIST"
  echo "TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE"
  echo "MICRO_BATCH_SIZE_PER_GPU=$MICRO_BATCH_SIZE_PER_GPU"
  echo "DROP_LAST=$DROP_LAST"
  echo "MAX_LENGTH=$MAX_LENGTH"
} > "$GRID_ROOT/grid_config.env"

for lr in $LRS; do
  for ep in $EPOCHS_LIST; do
    run_name="${RUN_GROUP}_lr${lr}_ep${ep}_b${TRAIN_BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)"
    echo "=== $run_name ==="
    cmd=(bash "$SCRIPT_DIR/run_supervised_sft.sh")
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "TRAIN_FILE=$TRAIN_FILE VAL_FILE=$VAL_FILE RUN_NAME=$run_name LR=$lr TOTAL_EPOCHS=$ep OUT_ROOT=$OUT_ROOT TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE MICRO_BATCH_SIZE_PER_GPU=$MICRO_BATCH_SIZE_PER_GPU DROP_LAST=$DROP_LAST MAX_LENGTH=$MAX_LENGTH SAVE_FREQ=$SAVE_FREQ TEST_FREQ=$TEST_FREQ ${cmd[*]}" | tee -a "$GRID_ROOT/dry_run_commands.txt"
    else
      TRAIN_FILE="$TRAIN_FILE" VAL_FILE="$VAL_FILE" RUN_NAME="$run_name" LR="$lr" TOTAL_EPOCHS="$ep" OUT_ROOT="$OUT_ROOT" TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE" MICRO_BATCH_SIZE_PER_GPU="$MICRO_BATCH_SIZE_PER_GPU" DROP_LAST="$DROP_LAST" MAX_LENGTH="$MAX_LENGTH" SAVE_FREQ="$SAVE_FREQ" TEST_FREQ="$TEST_FREQ" "${cmd[@]}"
      echo "$OUT_ROOT/logs/${run_name}.log" >> "$GRID_ROOT/logs.txt"
    fi
  done
done

if [[ -f "$GRID_ROOT/logs.txt" ]]; then
  "$PYTHON" "$SCRIPT_DIR/summarize_sft_logs.py" \
    --logs $(cat "$GRID_ROOT/logs.txt") \
    --out-dir "$GRID_ROOT/report"
fi

echo "GRID_ROOT=$GRID_ROOT"
