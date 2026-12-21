#!/usr/bin/env bash
set -euo pipefail
save_path="${SEARCH_DATA:-./data/searchR1}"
exec "${PYTHON_BIN:-python3}" "$(dirname -- "${BASH_SOURCE[0]}")/retrieval_server.py" \
  --index_path "$save_path/e5_Flat.index" \
  --corpus_path "$save_path/wiki-18.jsonl" \
  --topk 3 --retriever_name e5 \
  --retriever_model "${E5_MODEL:-intfloat/e5-base-v2}" \
  --faiss_gpu --port 8000
