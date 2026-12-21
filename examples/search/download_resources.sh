#!/usr/bin/env bash
#
# Download and prepare the Search-R1 retrieval resources on the persistent
# selected data directory. Downloads resume from their .incomplete files.
#
# Usage:
#   bash examples/search/download_resources.sh
#
# Optional Hugging Face endpoint override:
#   HF_ENDPOINT=https://huggingface.co bash examples/search/download_resources.sh
#
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SEARCH_DATA:?Set SEARCH_DATA to the retrieval data directory}"
: "${E5_MODEL:?Set E5_MODEL to the encoder directory}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-3600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export PYTHONNOUSERSITE=1

PYTHON="${PYTHON_BIN:-python}"
HF_CLI="${HF_CLI:-hf}"

for executable in "$PYTHON" "$HF_CLI"; do
    if [[ -z "$(command -v "$executable")" ]]; then
        echo "Missing executable: $executable" >&2
        exit 1
    fi
done

mkdir -p "$SEARCH_DATA" "$E5_MODEL"
cd "$REPO_DIR"

echo "Hugging Face endpoint: $HF_ENDPOINT"
echo "Search data:           $SEARCH_DATA"
echo "E5 model:              $E5_MODEL"
echo
echo "[1/3] Downloading index parts and corpus (automatic resume enabled)..."
"$PYTHON" examples/search/searchr1_download.py --local_dir "$SEARCH_DATA"

for part in part_aa part_ab; do
    if [[ ! -s "$SEARCH_DATA/$part" ]]; then
        echo "Missing or empty downloaded part: $SEARCH_DATA/$part" >&2
        exit 1
    fi
done

echo
echo "[2/3] Preparing the FAISS index and decompressed corpus..."
if [[ -s "$SEARCH_DATA/e5_Flat.index" ]]; then
    echo "Keeping existing index: $SEARCH_DATA/e5_Flat.index"
else
    rm -f "$SEARCH_DATA/e5_Flat.index.partial"
    cat "$SEARCH_DATA/part_aa" "$SEARCH_DATA/part_ab" \
        > "$SEARCH_DATA/e5_Flat.index.partial"
    mv "$SEARCH_DATA/e5_Flat.index.partial" "$SEARCH_DATA/e5_Flat.index"
fi

if [[ -s "$SEARCH_DATA/wiki-18.jsonl" ]]; then
    echo "Keeping existing corpus: $SEARCH_DATA/wiki-18.jsonl"
else
    if [[ ! -s "$SEARCH_DATA/wiki-18.jsonl.gz" ]]; then
        echo "Missing compressed corpus: $SEARCH_DATA/wiki-18.jsonl.gz" >&2
        exit 1
    fi
    rm -f "$SEARCH_DATA/wiki-18.jsonl.partial"
    gzip -dc "$SEARCH_DATA/wiki-18.jsonl.gz" \
        > "$SEARCH_DATA/wiki-18.jsonl.partial"
    mv "$SEARCH_DATA/wiki-18.jsonl.partial" "$SEARCH_DATA/wiki-18.jsonl"
fi

echo
echo "[3/3] Downloading the E5 encoder (automatic resume enabled)..."
"$HF_CLI" download intfloat/e5-base-v2 --local-dir "$E5_MODEL"

required_paths=(
    "$SEARCH_DATA/e5_Flat.index"
    "$SEARCH_DATA/wiki-18.jsonl"
    "$E5_MODEL/config.json"
)
for path in "${required_paths[@]}"; do
    if [[ ! -s "$path" ]]; then
        echo "Resource preparation failed; missing or empty: $path" >&2
        exit 1
    fi
done

echo
echo "Search retrieval resources are ready."
du -sh "$SEARCH_DATA" "$E5_MODEL"
