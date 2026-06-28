#!/usr/bin/env bash
# Track a clip of a video with FDTA, then render an overlay video.
#
# Usage:
#   ./run_track.sh [options]
#
# Options (all have defaults):
#   -m MODEL      dancetrack | sportsmot           (default: dancetrack)
#   -s START      clip start, seconds              (default: 953)
#   -d DURATION   clip duration, seconds           (default: 120)
#   -v VIDEO      input video path                 (default: the .mp4 in repo root)
#   -g GPU        CUDA device id                   (default: 1)
#   -h            show this help
#
# Examples:
#   ./run_track.sh                          # dancetrack, 953s..+120s
#   ./run_track.sh -m sportsmot             # sportsmot on the same clip
#   ./run_track.sh -m sportsmot -s 600 -d 60
set -euo pipefail
# conda activate /mnt/Shared-Storage/ayan_workspace/envs/vllm_env (for FDTA)
# conda activate /mnt/Shared-Storage/ayan_workspace/inverse-foley/wan-env (for SAM3 )
# --- resolve repo root (dir of this script) ---
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# --- defaults ---
MODEL="dancetrack"
START=953
DURATION=120
VIDEO="$ROOT/All My Sons UIL OAP 2022 [xIDnGeth4x8].mp4"
GPU=1
PYTHON="/mnt/Shared-Storage/ayan_workspace/envs/vllm_env/bin/python"

usage() { sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while getopts "m:s:d:v:g:h" opt; do
  case "$opt" in
    m) MODEL="$OPTARG" ;;
    s) START="$OPTARG" ;;
    d) DURATION="$OPTARG" ;;
    v) VIDEO="$OPTARG" ;;
    g) GPU="$OPTARG" ;;
    h) usage 0 ;;
    *) usage 1 ;;
  esac
done

# --- map model -> config + checkpoint ---
case "$MODEL" in
  dancetrack) CONFIG="configs/dancetrack.yaml"; CKPT="checkpoints/DanceTrack.pth"; CKPT_NAME="DanceTrack" ;;
  sportsmot)  CONFIG="configs/sportsmot.yaml";  CKPT="checkpoints/SportsMOT.pth";  CKPT_NAME="SportsMOT" ;;
  *) echo "Unknown model '$MODEL' (use dancetrack|sportsmot)"; exit 1 ;;
esac

[[ -f "$VIDEO" ]] || { echo "Video not found: $VIDEO"; exit 1; }
[[ -f "$CKPT"  ]] || { echo "Checkpoint not found: $CKPT"; exit 1; }

SEQ="datasets/DanceTrack/test/all_my_sons"   # reuses the DanceTrack directory loader
IMG="$SEQ/img1"

echo ">> [1/3] extracting ${DURATION}s from ${START}s of $(basename "$VIDEO")"
rm -rf "$IMG"; mkdir -p "$IMG"
ffmpeg -loglevel error -ss "$START" -t "$DURATION" -i "$VIDEO" \
       -start_number 1 -qscale:v 2 "$IMG/%08d.jpg"

N=$(find "$IMG" -name '*.jpg' | wc -l)
W=$(ffprobe -v error -select_streams v:0 -show_entries stream=width  -of csv=p=0 "$VIDEO")
H=$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$VIDEO")
cat > "$SEQ/seqinfo.ini" <<EOF
[Sequence]
name=all_my_sons
imDir=img1
frameRate=24
seqLength=$N
imWidth=$W
imHeight=$H
imExt=.jpg
EOF
echo "   extracted $N frames (${W}x${H})"

echo ">> [2/3] inference with $MODEL checkpoint on GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" submit_and_evaluate.py \
  --data-root ./datasets/ \
  --inference-mode submit \
  --config-path "$CONFIG" \
  --inference-model "$CKPT" \
  --outputs-dir ./outputs/ \
  --inference-dataset DanceTrack \
  --inference-split test

TRACKS="outputs/submit/default/DanceTrack/test/${CKPT_NAME}/tracker/all_my_sons.txt"
OUT_VID="outputs/all_my_sons_${MODEL}_${START}s_${DURATION}s.mp4"

echo ">> [3/3] rendering overlay video"
"$PYTHON" tools/visualize_tracks.py \
  --frames "$IMG" --tracks "$TRACKS" --out "$OUT_VID" --fps 24

DETS=$(wc -l < "$TRACKS"); IDS=$(cut -d, -f2 "$TRACKS" | sort -un | wc -l)
echo ""
echo "DONE  model=$MODEL  frames=$N  detections=$DETS  unique_ids=$IDS"
echo "  tracks: $TRACKS"
echo "  video : $OUT_VID"
