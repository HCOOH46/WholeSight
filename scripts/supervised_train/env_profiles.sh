#!/usr/bin/env bash

supervised_sft_load_profile() {
  export SUPERVISED_SFT_PROFILE_RESOLVED=external
  export VERL_ROOT=${VERL_ROOT:?Set VERL_ROOT to this source tree}
  export PYTHON=${PYTHON:-python3}
  export MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the base model}
  export ORIG_MODEL=${ORIG_MODEL:-$MODEL_PATH}
  export OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT for checkpoints and logs}
  export SUPERVISED_SFT_DATA_PREFIX_FROM=${SFT_PATH_PREFIX_FROM:-}
  export SUPERVISED_SFT_DATA_PREFIX_TO=${SFT_PATH_PREFIX_TO:-}
}

supervised_sft_map_path() {
  local path="$1"
  if [[ -n "${SUPERVISED_SFT_DATA_PREFIX_FROM:-}" \
        && -n "${SUPERVISED_SFT_DATA_PREFIX_TO:-}" \
        && "$path" == "$SUPERVISED_SFT_DATA_PREFIX_FROM"* ]]; then
    printf '%s\n' "$SUPERVISED_SFT_DATA_PREFIX_TO${path#$SUPERVISED_SFT_DATA_PREFIX_FROM}"
  else
    printf '%s\n' "$path"
  fi
}

supervised_sft_require_path() {
  local label="$1"
  local path="$2"
  if [[ -n "$path" && "$path" != null && ! -e "$path" ]]; then
    echo "Missing $label: $path" >&2
    return 3
  fi
}
