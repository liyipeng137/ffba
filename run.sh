#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash run.sh <dataset_path> <output_dir> [extra run.py args...]"
  echo "Example: bash run.sh data/tanks_and_temples/Barn/images outputs/barn/run01"
  exit 1
fi

DATASET="$1"
OUTPUT_DIR="$2"
shift 2

if [[ ! -d "${DATASET}" && ! -f "${DATASET}" ]]; then
  echo "Error: dataset path not found: ${DATASET}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec python "${SCRIPT_DIR}/run.py" \
  --dataset "${DATASET}" \
  --output_dir "${OUTPUT_DIR}" \
  "$@"
