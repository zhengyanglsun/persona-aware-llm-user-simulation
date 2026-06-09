#!/usr/bin/env bash
# Download MIND (MINDlarge + MINDsmall_train + MINDsmall_dev) and verify SHA-256.
#
# Pinning policy:
# - SHA-256 of each archive is read from configs/datasets/mind.yaml::source.archives[*].sha256.
# - If a pinned value is null we download, compute the hash, and print it so the
#   user can paste it into the config (refuse-by-default until pinned).
# - If a pinned value is present we refuse to proceed on hash mismatch.
#
# URLs are also read from the config; see https://msnews.github.io/ for the
# official MIND download page.
#
# Required: curl, shasum (or sha256sum), python3 (for YAML parse via a small inline script).
#
# Usage:
#   bash scripts/download_mind.sh [--allow-unpinned]
#
# Flags:
#   --allow-unpinned    proceed even if config has null SHA (prints freshly-computed hash)
#
# Exit codes:
#   0  success (all hashes match the config)
#   2  config not found, URL missing, or SHA mismatch
#   3  required tool missing

set -euo pipefail

ALLOW_UNPINNED=0
if [ "${1:-}" = "--allow-unpinned" ]; then
  ALLOW_UNPINNED=1
fi

CONFIG="configs/datasets/mind.yaml"
DATA_DIR="data/raw/mind"
mkdir -p "$DATA_DIR"

if [ ! -f "$CONFIG" ]; then
  echo "ERROR: $CONFIG not found. Are you running this from the repo root?" >&2
  exit 2
fi

for tool in curl python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not on PATH." >&2
    exit 3
  fi
done

# Pick a SHA-256 binary that exists on this OS.
if command -v sha256sum >/dev/null 2>&1; then
  SHA="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA="shasum -a 256"
else
  echo "ERROR: need sha256sum or shasum on PATH." >&2
  exit 3
fi

# Parse the archives array out of the YAML using PyYAML.
ARCHIVES_TSV=$(python3 - "$CONFIG" <<'PY'
import sys
try:
    import yaml
except ImportError:
    print("PYYAML_MISSING", end="")
    sys.exit(0)
with open(sys.argv[1]) as fh:
    cfg = yaml.safe_load(fh)
for a in cfg.get("source", {}).get("archives", []):
    print("{name}\t{url}\t{sha}".format(
        name=a.get("name", ""),
        url=a.get("url") or "",
        sha=a.get("sha256") or "",
    ))
PY
)

if [ "$ARCHIVES_TSV" = "PYYAML_MISSING" ]; then
  echo "ERROR: PyYAML is required to read $CONFIG. Run 'make setup' first." >&2
  exit 3
fi

if [ -z "$ARCHIVES_TSV" ]; then
  echo "ERROR: no archives declared in $CONFIG::source.archives" >&2
  exit 2
fi

STATUS=0
while IFS=$'\t' read -r NAME URL EXPECTED_SHA; do
  [ -z "$NAME" ] && continue
  DEST="$DATA_DIR/${NAME}.zip"

  if [ -z "$URL" ]; then
    echo "ERROR[$NAME]: url is null in $CONFIG. Pin it before running this script." >&2
    STATUS=2
    continue
  fi

  if [ ! -f "$DEST" ]; then
    echo "[$NAME] downloading from $URL"
    curl -fL --retry 3 --retry-delay 5 -o "$DEST" "$URL" || {
      echo "ERROR[$NAME]: curl failed." >&2
      STATUS=2
      continue
    }
  else
    echo "[$NAME] already present at $DEST; skipping download"
  fi

  ACTUAL_SHA=$($SHA "$DEST" | awk '{print $1}')
  if [ -z "$EXPECTED_SHA" ]; then
    echo "[$NAME] SHA-256 (not pinned): $ACTUAL_SHA"
    if [ "$ALLOW_UNPINNED" -eq 0 ]; then
      echo "ERROR[$NAME]: SHA not pinned in $CONFIG. Add it (sha256: $ACTUAL_SHA) and re-run, or pass --allow-unpinned." >&2
      STATUS=2
    fi
  elif [ "$ACTUAL_SHA" = "$EXPECTED_SHA" ]; then
    echo "[$NAME] SHA-256 match: $ACTUAL_SHA"
  else
    echo "ERROR[$NAME]: SHA-256 mismatch. expected=$EXPECTED_SHA actual=$ACTUAL_SHA" >&2
    STATUS=2
  fi
done <<< "$ARCHIVES_TSV"

exit "$STATUS"
