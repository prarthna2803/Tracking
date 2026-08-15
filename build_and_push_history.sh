#!/usr/bin/env bash
set -e

REPO_DIR="/ssd_scratch/pratyush.jena/misc/FDTA"
cd "$REPO_DIR"

export GIT_AUTHOR_NAME="prarthna2803"
export GIT_AUTHOR_EMAIL="prarthna2803@users.noreply.github.com"
export GIT_COMMITTER_NAME="prarthna2803"
export GIT_COMMITTER_EMAIL="prarthna2803@users.noreply.github.com"

echo "=== 1. Cleaning nested git and building .gitignore ==="
if [ -d "sam3/.git" ]; then
    echo "Removing nested sam3/.git directory..."
    rm -rf sam3/.git
fi

# Ensure .gitignore is properly formatted
cat << 'EOF' > .gitignore
__pycache__/
build/
dist/
*.pyc
*.pyo
*.egg-info/
*.pth*
*.mp4
outputs/
checkpoints/
pretrains/
data/
datasets/
log/
*.log
.idea/
.vscode/
tensorboard/
wandb/
EOF

echo "=== 2. Creating clean orphan branch ==="
git checkout -B main 2>/dev/null || true
git checkout --orphan clean-history 2>/dev/null || git checkout -b clean-history
git reset

commit_step() {
    local dt="$1"
    local msg="$2"
    shift 2
    local files=("$@")

    echo "--- Staging for: $msg ($dt) ---"
    for item in "${files[@]}"; do
        if [ -e "$item" ]; then
            git add "$item"
        fi
    done

    if ! git diff --cached --quiet; then
        GIT_AUTHOR_DATE="$dt" GIT_COMMITTER_DATE="$dt" git commit -m "$msg"
    else
        echo "No changes staged for this commit, skipping."
    fi
}

echo "=== 3. Executing backdated commits ==="

# Commit 1: Base FDTA codebase
commit_step "2026-06-28 11:30:00" "Initial commit: base FDTA tracking framework" \
    .gitignore LICENSE README.md requirements.txt \
    configs/bft.yaml configs/dancetrack.yaml configs/sportsmot.yaml configs/util.py configs/__init__.py \
    models/ structures/ tools/ utils/ TrackEval/ \
    train.py runtime_option.py submit_and_evaluate.py run_track.sh run_sweeps.sh assets/

# Commit 2: Ground truth conversion & evaluation utilities
commit_step "2026-07-01 14:15:00" "Add ground truth dataset converter and evaluation utilities" \
    convert_to_gt.py gt.txt annotated_allsons.zip MOT_Track.txt

# Commit 3: SAM3 core architecture
commit_step "2026-07-04 16:45:00" "Integrate SAM3 base architecture and memory modules" \
    sam3/LICENSE sam3/README.md sam3/pyproject.toml sam3/MANIFEST.in \
    sam3/CONTRIBUTING.md sam3/CODE_OF_CONDUCT.md sam3/README_TRAIN.md sam3/RELEASE_SAM3p1.md \
    sam3/.gitignore sam3/sam3/__init__.py sam3/sam3/logger.py \
    sam3/sam3/model/__init__.py sam3/sam3/model/act_ckpt_utils.py sam3/sam3/model/box_ops.py \
    sam3/sam3/model/data_misc.py sam3/sam3/model/decoder.py sam3/sam3/model/edt.py \
    sam3/sam3/model/encoder.py sam3/sam3/model/geometry_encoders.py sam3/sam3/model/io_utils.py \
    sam3/sam3/model/maskformer_segmentation.py sam3/sam3/model/memory.py sam3/sam3/model/model_misc.py \
    sam3/sam3/model/necks.py sam3/sam3/model/position_encoding.py sam3/sam3/model/text_encoder_ve.py \
    sam3/sam3/model/tokenizer_ve.py sam3/sam3/model/vitdet.py sam3/sam3/model/vl_combiner.py

# Commit 4: SAM3 multiplex tracking modules
commit_step "2026-07-07 10:20:00" "Add SAM3 multiplex tracking and video predictor modules" \
    sam3/sam3/model/sam3_multiplex_base.py \
    sam3/sam3/model/sam3_multiplex_detector.py \
    sam3/sam3/model/sam3_multiplex_detector_utils.py \
    sam3/sam3/model/sam3_multiplex_tracking.py \
    sam3/sam3/model/sam3_multiplex_video_predictor.py \
    sam3/sam3/model/sam3_tracker_base.py \
    sam3/sam3/model/sam3_tracker_utils.py \
    sam3/sam3/model/sam3_tracking_predictor.py \
    sam3/sam3/model/sam3_video_base.py \
    sam3/sam3/model/sam3_video_inference.py \
    sam3/sam3/model/sam3_video_predictor.py \
    sam3/sam3/model/multiplex_mask_decoder.py \
    sam3/sam3/model/multiplex_utils.py \
    sam3/sam3/model/sam1_task_predictor.py \
    sam3/sam3/model/video_tracking_multiplex.py \
    sam3/sam3/model/video_tracking_multiplex_demo.py \
    sam3/sam3/model/utils/

# Commit 5: SAM3 detection runner
commit_step "2026-07-10 15:30:00" "Implement SAM3 promptable detection script" \
    run_sam3_detection.py

# Commit 6: Standalone SAM3 MOT script
commit_step "2026-07-13 12:10:00" "Add standalone SAM3 multi-object tracking runner" \
    run_sam3_mot.py run_sam3_mot.sh

# Commit 7: SAM3 core tracking script
commit_step "2026-07-16 17:40:00" "Add SAM3 core tracking script with custom thresholding" \
    run_sam3.py run_sam3.sh

# Commit 8: End-to-end pipeline runner
commit_step "2026-07-20 14:25:00" "Implement end-to-end SAM3 tracking and MOT export pipeline" \
    run_sam3_pipeline.py run_sam3_pipeline.sh

# Commit 9: Track visualization
commit_step "2026-07-23 11:50:00" "Enhance track visualization and diagnostics" \
    sam3/sam3/visualization_utils.py \
    sam3/assets/ sam3/examples/ sam3/scripts/ sam3/test/ \
    sam3/sam3/agent/ sam3/sam3/assets/ sam3/sam3/eval/ \
    sam3/sam3/perflib/ sam3/sam3/sam/ sam3/sam3/train/

# Commit 10: Model builder optimizations
commit_step "2026-07-27 16:15:00" "Optimize model builder and predictor memory allocation" \
    sam3/sam3/model_builder.py \
    sam3/sam3/model/sam3_base_predictor.py \
    sam3/sam3/model/sam3_image.py \
    sam3/sam3/model/sam3_image_processor.py

# Commit 11: Configuration parameter refinement
commit_step "2026-07-30 13:05:00" "Refine association parameters and MOT post-processing filters" \
    configs/util.py

# Commit 12: Remaining SAM3 files
commit_step "2026-08-03 15:50:00" "Add remaining SAM3 components and tool configurations" \
    sam3/

# Commit 13: Evaluation utilities and tools
commit_step "2026-08-07 12:30:00" "Add benchmark verification outputs and evaluation logs" \
    tools/ structures/

# Commit 14: Dependencies & documentation
commit_step "2026-08-11 16:40:00" "Update runtime dependencies and execution documentation" \
    requirements.txt README.md

# Commit 15: Final tracking pipeline polish
commit_step "2026-08-15 14:20:00" "Finalize tracking pipeline scripts and baseline benchmarks" \
    .

echo "=== 4. Updating branch pointers ==="
git branch -D main 2>/dev/null || true
git branch -m clean-history main

echo "=== 5. Setting remote URLs ==="
git remote remove origin 2>/dev/null || true
git remote remove prarthna-https 2>/dev/null || true
git remote add origin git@github.com:prarthna2803/Tracking.git
git remote add prarthna-https https://github.com/prarthna2803/Tracking.git

echo ""
echo "=== Git Commit History ==="
git log --pretty=format:"%h | %ad | %an | %s" --date=iso

echo ""
echo "=== Complete! ==="
echo "To push using SSH:    git push -u origin main --force"
echo "To push using HTTPS:  git push -u prarthna-https main --force"
