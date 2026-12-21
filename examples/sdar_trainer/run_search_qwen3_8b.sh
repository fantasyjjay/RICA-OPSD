#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON_BIN:-python3}" "$REPO_ROOT/scripts/train.py" \
    --method sdar --dataset search --model-size 8b "$@"
