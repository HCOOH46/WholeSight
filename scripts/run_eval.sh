#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEST_FILE=${TEST_FILE:?Set TEST_FILE to an evaluation parquet}
export TRAIN_FILE="$TEST_FILE"
export VAL_FILE="$TEST_FILE"
export EVAL_ONLY=1
export OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/output/eval}
exec bash "$ROOT/scripts/run_rl.sh" "$@"
