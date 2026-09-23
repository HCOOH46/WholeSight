#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env_profiles.sh"
supervised_sft_load_profile
CKPT_DIR=${CKPT_DIR:?Set CKPT_DIR to a verl FSDP global_step directory}
TARGET_DIR=${TARGET_DIR:?Set TARGET_DIR to output HF model directory}
CKPT_DIR=$(supervised_sft_map_path "$CKPT_DIR")
TARGET_DIR=$(supervised_sft_map_path "$TARGET_DIR")
supervised_sft_require_path CKPT_DIR "$CKPT_DIR"
supervised_sft_require_path ORIG_MODEL "$ORIG_MODEL"
TMP_DIR=${TMP_DIR:-${TARGET_DIR}.tmp_single}

cd "$VERL_ROOT"
if [[ ! -f "$CKPT_DIR/fsdp_config.json" ]]; then
  echo "Missing FSDP checkpoint metadata: $CKPT_DIR/fsdp_config.json" >&2
  exit 2
fi
if [[ -e "$TARGET_DIR" || -e "$TMP_DIR" ]]; then
  echo "Target or temp path exists. TARGET_DIR=$TARGET_DIR TMP_DIR=$TMP_DIR" >&2
  exit 3
fi

PYTHONPATH="$VERL_ROOT" "$PYTHON" -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$CKPT_DIR" \
  --target_dir "$TMP_DIR" \
  --trust-remote-code

PYTHONPATH="$VERL_ROOT" "$PYTHON" - <<PY
from pathlib import Path
import shutil
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoProcessor
src=Path("$TMP_DIR")
orig=Path("$ORIG_MODEL")
out=Path("$TARGET_DIR")
out.mkdir(parents=True)
model=AutoModelForImageTextToText.from_pretrained(src, trust_remote_code=True, dtype='auto', low_cpu_mem_usage=True)
model.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')
AutoTokenizer.from_pretrained(src, trust_remote_code=True).save_pretrained(out)
AutoProcessor.from_pretrained(src, trust_remote_code=True).save_pretrained(out)
for name in ['vocab.json','merges.txt','preprocessor_config.json','video_preprocessor_config.json','chat_template.jinja','generation_config.json']:
    s=orig/name
    if s.exists() and not (out/name).exists():
        shutil.copy2(s, out/name)
print('HF_QWEN_MODEL_DIR', out)
print('FILES', sorted(p.name for p in out.iterdir()))
PY
