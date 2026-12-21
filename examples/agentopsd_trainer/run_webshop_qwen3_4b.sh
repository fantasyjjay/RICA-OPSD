#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON_BIN:-python3}" "$REPO_ROOT/scripts/train.py" \
    --method agentopsd --dataset webshop --model-size 4b "$@"
