#!/usr/bin/env bash
# Sweep script to run SAM 3.1 tracking with varying multiplex mask counts: 1, 2, 4, 8, 16, 32.
# It processes the full 120-second video clip.
# If any run fails, it logs the error and continues to the next configuration.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Target counts to sweep
COUNTS=(1 2 4 8 16 32)

# Default options
START_TIME=953
DURATION=120
PROMPT="person"
GPU=1
VERSION="sam3.1"

# Create logs directory
mkdir -p "$ROOT/logs"

echo "=================================================="
echo "Starting SAM 3.1 Multiplex Count Sweep Analysis"
echo "Processing clip: start=${START_TIME}s, duration=${DURATION}s"
echo "Target Multiplex Counts: ${COUNTS[*]}"
echo "=================================================="

for count in "${COUNTS[@]}"; do
    echo ""
    echo ">> [Sweep] Running SAM 3.1 with multiplex count: ${count}..."
    LOG_FILE="$ROOT/logs/sweep_m${count}.log"
    
    # Run the modular tracking script
    if ./run_sam3_pipeline.sh -s "$START_TIME" -d "$DURATION" -g "$GPU" -m "$VERSION" -p "$PROMPT" -c "$count" > "$LOG_FILE" 2>&1; then
        echo "   [Sweep] Success! Output stored under run directory and log saved to $LOG_FILE"
    else
        echo "   [Sweep] Error: Run failed for multiplex count ${count}. Checked log file: $LOG_FILE. Continuing sweep..."
    fi
done

echo ""
echo "=================================================="
echo "Sweep run finished. Logs saved under $ROOT/logs/"
echo "=================================================="
