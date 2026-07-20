#!/usr/bin/env bash
# Track a clip of a video with SAM3/3.1, and save structured outputs (MOT, RLE masks, embeddings, scores).
#
# Usage:
#   ./run_sam3_pipeline.sh [options]
#
# Options (all have defaults):
#   -p PROMPT     Text prompt to segment and track  (default: person)
#   -m VERSION    sam3 | sam3.1                     (default: sam3.1)
#   -s START      clip start, seconds              (default: 953)
#   -d DURATION   clip duration, seconds           (default: 120)
#   -v VIDEO      input video path                 (default: the .mp4 in repo root)
#   -g GPU        CUDA device id                   (default: 1)
#   -h            show this help
#
# Examples:
#   ./run_sam3_pipeline.sh
#   ./run_sam3_pipeline.sh -p "actor"
set -euo pipefail

# --- resolve repo root (dir of this script) ---
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# --- defaults ---
PROMPT="person"
VERSION="sam3.1"
START=953
DURATION=120
VIDEO="$ROOT/All My Sons UIL OAP 2022 [xIDnGeth4x8].mp4"
GPU=1
PYTHON="/ssd_scratch/miniconda3/envs/sam3/bin/python"
SAM3_DIR="$ROOT/sam3"

MC_COUNT=16
export PATH="/ssd_scratch/miniconda3/envs/sam3/bin:$PATH"

usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while getopts "p:m:s:d:v:g:c:h" opt; do
  case "$opt" in
    p) PROMPT="$OPTARG" ;;
    m) VERSION="$OPTARG" ;;
    s) START="$OPTARG" ;;
    d) DURATION="$OPTARG" ;;
    v) VIDEO="$OPTARG" ;;
    g) GPU="$OPTARG" ;;
    c) MC_COUNT="$OPTARG" ;;
    h) usage 0 ;;
    *) usage 1 ;;
  esac
done

[[ -f "$VIDEO" ]] || { echo "Video not found: $VIDEO"; exit 1; }
[[ -d "$SAM3_DIR" ]] || { echo "SAM3 package directory not found: $SAM3_DIR"; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python interpreter not found: $PYTHON"; exit 1; }

echo ">> Launching SAM3 Modular Output Writer Pipeline..."
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" PYTHONPATH="$SAM3_DIR" "$PYTHON" "$ROOT/run_sam3_pipeline.py" \
  --video "$VIDEO" \
  --out-dir "$ROOT/outputs" \
  --prompt "$PROMPT" \
  --start "$START" \
  --duration "$DURATION" \
  --gpu "$GPU" \
  --version "$VERSION" \
  --multiplex-count "$MC_COUNT"

