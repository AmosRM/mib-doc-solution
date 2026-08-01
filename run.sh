#!/usr/bin/env bash
set -euo pipefail

input_dir="${1:?usage: run.sh <input_pdf_dir> <output_path>}"
output_path="${2:?usage: run.sh <input_pdf_dir> <output_path>}"

export PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-/tmp}"
export HOME="${HOME:-/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-cache}"
export TESSDATA_PREFIX="${TESSDATA_PREFIX:-/usr/share/tesseract-ocr/5/tessdata}"

mkdir -p "$XDG_CACHE_HOME"

# Optional diagnostics sink for baseline measurement runs.
if [[ -n "${MIB_DIAGNOSTICS_PATH:-}" ]]; then
  mkdir -p "$(dirname "$MIB_DIAGNOSTICS_PATH")"
fi

exec python -m mib_pipeline.cli "$input_dir" "$output_path"
