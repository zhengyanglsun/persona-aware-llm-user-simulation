#!/usr/bin/env bash
# Capture the current execution environment under artifacts/_env/<env_hash>/.
#
# Records:
# - pip freeze
# - conda env export --no-builds
# - nvidia-smi -q
# - resolves env_hash = sha256 over the sorted concat of the three above.

set -euo pipefail

OUT_PARENT="artifacts/_env"
mkdir -p "$OUT_PARENT"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

pip freeze > "$TMP/pip_freeze.txt"
if command -v conda >/dev/null 2>&1; then
  conda env export --no-builds > "$TMP/conda_env.yml" || true
else
  printf '# conda not on PATH\n' > "$TMP/conda_env.yml"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -q > "$TMP/nvidia_smi.txt" || true
else
  printf 'nvidia-smi not on PATH\n' > "$TMP/nvidia_smi.txt"
fi

ENV_HASH=$(cat "$TMP/pip_freeze.txt" "$TMP/conda_env.yml" "$TMP/nvidia_smi.txt" \
  | shasum -a 256 \
  | awk '{print substr($1, 1, 16)}')

DEST="$OUT_PARENT/$ENV_HASH"
mkdir -p "$DEST"
cp "$TMP/pip_freeze.txt" "$DEST/pip_freeze.txt"
cp "$TMP/conda_env.yml"  "$DEST/conda_env.yml"
cp "$TMP/nvidia_smi.txt" "$DEST/nvidia_smi.txt"
printf '%s\n' "$ENV_HASH" > "$DEST/env_hash.txt"

echo "env_hash=$ENV_HASH"
echo "dest=$DEST"
