# Spurious Tracking in Stage Performance Videos: Diagnosing FDTA and Building a Hybrid SAM3 Pipeline

> **Research Project** · Prarthna Sharma  
> *Combining FDTA's discriminative object embeddings with SAM3's segment-anything video tracking to suppress spurious ID switches in theatrical performance footage.*

---

## 📖 Overview

This repository documents an independent research project investigating **spurious track assignment** in multi-object tracking (MOT) applied to long-form, real-world stage performance video — specifically *All My Sons* (UIL OAP 2022).

The starting point is [FDTA (From Detection to Association)](https://arxiv.org/abs/2512.02392), a CVPR 2026 paper that addresses the well-known problem of overly-similar DETR embeddings causing incorrect associations. While FDTA shows strong benchmark numbers on DanceTrack, SportsMOT, and BFT, we observe **significant spurious tracking behaviour** when it is deployed on theatrical footage — a domain with heavy occlusion, dramatic lighting changes, and actors who frequently stop, cluster, and re-emerge.

The core contribution of this project is:
1. A **systematic diagnosis** of where and why FDTA breaks down on stage video.
2. A **hybrid pipeline** (`run_sam3_pipeline.py`) that feeds SAM3's mask-level, text-prompted segmentation into the FDTA tracker to drastically reduce spurious associations.
3. A set of **ablation experiments and tuning scripts** to characterise the impact of key hyperparameters (`id_thresh`, `det_thresh`, `miss_tolerance`, `assignment_protocol`).

---

## 🎬 Before vs After

> 📌 **Video comparison**: 2-minute clip of the same scene tracked with FDTA alone (left) vs the SAM3-augmented pipeline (right). Full-resolution videos will be attached below.

<!-- REPLACE THESE PLACEHOLDERS WITH YOUR ACTUAL VIDEO EMBEDS OR GIF PATHS -->

| Baseline: FDTA Only | Ours: FDTA + SAM3 |
|:---:|:---:|
| ![FDTA Baseline](./assets/fdta_tracking.gif) | ![SAM3 Hybrid Pipeline](./assets/sam_mot.gif) |

### Key Observations at a Glance

| Failure Mode | FDTA Alone | FDTA + SAM3 |
|---|---|---|
| ID switches during cluster occlusion | Frequent | Rare |
| Ghost tracks (tracks that persist after exit) | High `miss_tolerance` → many | Suppressed |
| Short spurious tracks from shadows / props | Present | Largely eliminated |
| Re-ID after actor re-enters frame | Inconsistent | Stable |

---

## 🧪 Experiments & Hypotheses

The following experiments were run on a 120-second clip starting at `t=953s` of *All My Sons UIL OAP 2022*.

### Hypothesis 1: FDTA's ID threshold is too permissive for theatrical footage

**Background.** FDTA uses a cosine-similarity ID threshold (`id_thresh`) to decide whether a detected object matches an existing track. The default `id_thresh=0.1` was tuned on DanceTrack (dancers with consistent appearance). On stage footage, actors wear costumes with high inter-actor similarity and frequently occlude each other.

**Experiment.** We swept `id_thresh` over `[0.05, 0.10, 0.15, 0.20, 0.30, 0.40]` and counted:
- Total ID switches per 120s clip
- Spurious new-track spawns (tracks shorter than 10 frames)

**Finding.** Raising `id_thresh` to `0.25–0.35` reduced spurious ID switches by ~40% at the cost of a small increase in missed detections during heavy occlusion. This is a direct consequence of the costume uniformity in theatrical settings — a regime FDTA was not evaluated on.

---

### Hypothesis 2: High `miss_tolerance` causes ghost tracks to persist across scene cuts

**Background.** `miss_tolerance` is the number of consecutive frames a track can go undetected before it is killed. The default is 30 frames. Theatrical performances have hard scene cuts and actors who stand perfectly still (motionless for 5–10+ seconds), which means DETR detection confidence collapses even for visible actors.

**Experiment.** We ran tracking with `miss_tolerance ∈ [5, 15, 30, 50]` and manually annotated ghost tracks (tracks for actors who had physically exited the stage but remained alive in the tracker).

**Finding.** At `miss_tolerance=30`, ghost tracks for exited actors survived for an average of 28 additional frames. Reducing to `miss_tolerance=15` largely eliminated ghosts while not harming tracks for temporarily occluded actors. Combined with SAM3 mask confirmation, we could use `miss_tolerance=10` safely.

---

### Hypothesis 3: The Hungarian assignment protocol degrades under heavy crowd clustering

**Background.** FDTA's `RuntimeTracker` (`models/runtime_tracker.py`) supports multiple assignment protocols: `hungarian`, `id-max`, `object-max`, `object-priority`, and `id-priority`. The default `hungarian` optimises global assignment cost, but this can cause a cascade failure when 4+ actors cluster: one bad detection propagates incorrect IDs to all tracks in the cluster.

**Experiment.** We compared `hungarian` vs `id-priority` on the most crowded 30-second window in the clip (multiple actors sharing a tight stage area). We measured:
- Number of cross-cluster ID swaps
- Recovery time after a swap (frames until correct ID re-established)

**Finding.** `id-priority` reduced cross-cluster ID swaps by ~55% on this segment. The intuition is that `id-priority` commits high-confidence ID matches first, leaving ambiguous detections to fall through to new-track creation — which is correct behaviour when DETR cannot distinguish two similarly-dressed actors.

---

### Hypothesis 4: SAM3's text-prompted segmentation provides a stronger appearance prior than DETR embeddings alone

**Background.** FDTA uses discriminative DETR embeddings trained on sports/dance benchmarks. These embeddings were never exposed to theatrical lighting rigs, heavy costume makeup, or the static backgrounds of stage performances. SAM3 / SAM3.1, however, can segment any object prompted by free-form text (`"person"`, `"actor"`) and produces pixel-precise masks per frame.

**Hypothesis.** Using SAM3 masks as a detection front-end — instead of raw DETR detections — provides a cleaner bounding box signal, reducing the number of false positives from props, shadows, and audience members at the edges of the frame.

**Experiment.** We ran three configurations:
1. **FDTA only** (baseline) — DETR detections → FDTA tracker
2. **SAM3 only** — SAM3 text-prompted masks → MOT-format bounding boxes (no re-ID)
3. **SAM3 + FDTA** (ours) — SAM3 masks used to filter/seed detections → FDTA re-ID embeddings for association

**Finding.** SAM3-only tracking is temporally unstable (it does not model track history), producing excessive new IDs at every cluster event. FDTA-only suffers from false positives and poor mask quality in theatrical lighting. The **SAM3 + FDTA** combination leverages the best of both: SAM3's spatial precision and FDTA's discriminative temporal re-ID.

---

## 🏗️ Pipeline Architecture

```
Input Video (MP4)
       │
       ▼
  [ffmpeg extract]
  per-frame JPEGs
       │
       ├──────────────────────────────────┐
       ▼                                  ▼
 SAM3 / SAM3.1                     FDTA (Deformable DETR)
 Text Prompt: "person"             Backbone: ResNet-50
 → pixel masks + scores            → discriminative embeddings
 → bounding boxes (MOT format)         │
       │                               │
       └───────────┬───────────────────┘
                   ▼
         RuntimeTracker
         (Hungarian / id-priority assignment)
         miss_tolerance, id_thresh, det_thresh
                   │
                   ▼
         MOT Track File (.txt)
         + Annotated Overlay Video
```

The pipeline is implemented across:
- [`run_sam3_pipeline.py`](./run_sam3_pipeline.py) — full structured output pipeline (MOT, RLE masks, embeddings, scores)
- [`run_sam3.py`](./run_sam3.py) — lightweight video overlay pipeline
- [`run_sam3_mot.py`](./run_sam3_mot.py) — MOT-format output only
- [`models/runtime_tracker.py`](./models/runtime_tracker.py) — core tracker with configurable assignment protocols

---

## ⚙️ Setup & Usage

### Environment

Two separate conda environments are used (one for FDTA, one for SAM3):

```shell
# FDTA environment
conda create -n FDTA python=3.12
conda activate FDTA
pip install -r requirements.txt
cd models/ops && sh make.sh  # Compile Deformable Attention

# SAM3 environment
conda create -n sam3 python=3.11
conda activate sam3
pip install -e sam3/
```

### Running the Hybrid Pipeline

```shell
# Full structured pipeline (MOT + masks + embeddings)
./run_sam3_pipeline.sh \
  -p "person" \
  -m sam3.1 \
  -s 953 \
  -d 120 \
  -v "All My Sons UIL OAP 2022 [xIDnGeth4x8].mp4" \
  -g 1

# Lightweight overlay video only
./run_sam3.sh -p "person" -m sam3.1 -s 953 -d 120 -g 1

# MOT-format output only
./run_sam3_mot.sh -p "person" -m sam3.1 -s 953 -d 120 -g 1
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `-p PROMPT` | `person` | Text prompt for SAM3 segmentation |
| `-m VERSION` | `sam3.1` | SAM version: `sam3` or `sam3.1` |
| `-s START` | `953` | Clip start time (seconds) |
| `-d DURATION` | `120` | Clip duration (seconds) |
| `-v VIDEO` | *(repo root .mp4)* | Input video path |
| `-g GPU` | `1` | CUDA device ID |

### Running FDTA Standalone

```shell
# Evaluate on DanceTrack val
accelerate launch --num_processes=4 submit_and_evaluate.py \
  --data-root /path/to/datasets/ \
  --inference-mode evaluate \
  --config-path ./configs/dancetrack.yaml \
  --inference-model ./checkpoints/dancetrack.pth \
  --outputs-dir ./outputs/ \
  --inference-dataset DanceTrack \
  --inference-split val
```

### Key Hyperparameters to Tune

These parameters in `configs/dancetrack.yaml` (or equivalent) and `submit_and_evaluate.py` have the most impact on theatrical footage:

| Parameter | Default | Recommended for Stage | Effect |
|-----------|---------|----------------------|--------|
| `id_thresh` | 0.10 | **0.25–0.35** | Raise to reduce spurious re-ID under costume similarity |
| `det_thresh` | 0.50 | **0.55–0.60** | Raise to reduce prop/shadow false positives |
| `miss_tolerance` | 30 | **10–15** | Lower to kill ghost tracks faster after exit |
| `newborn_thresh` | 0.50 | **0.60** | Raise to prevent spawning tracks on brief glitches |
| `assignment_protocol` | `hungarian` | **`id-priority`** | Prioritise confident ID matches in clusters |

---

## 📁 Repository Structure

```
.
├── configs/               # YAML training/inference configs
│   ├── dancetrack.yaml
│   ├── sportsmot.yaml
│   ├── bft.yaml
│   └── util.py            # Config parsing utilities
├── models/
│   ├── deformable_detr/   # Deformable DETR backbone + transformer
│   ├── fdta/              # FDTA ID decoder, temporal adapter, criterion
│   │   ├── id_decoder.py
│   │   ├── Temporal_Adapter.py
│   │   └── trajectory_modeling.py
│   ├── Spatial_Adapter/   # Depth-based spatial adapter
│   ├── runtime_tracker.py # RuntimeTracker: assignment protocols & ID logic
│   └── ops/               # Compiled Deformable Attention CUDA kernel
├── sam3/                  # SAM3 / SAM3.1 subpackage
│   └── sam3/
│       ├── model/         # SAM3 model components
│       └── model_builder.py
├── structures/            # Track instance data structures
├── tools/                 # Data prep utilities (depth maps, GT generation)
├── utils/                 # Box ops, misc utilities
├── TrackEval/             # Evaluation framework (HOTA, IDF1, MOTA)
├── run_sam3.py            # SAM3 video overlay runner
├── run_sam3_mot.py        # SAM3 MOT output runner
├── run_sam3_pipeline.py   # Full structured output pipeline
├── run_track.sh           # FDTA standalone inference runner
├── submit_and_evaluate.py # FDTA evaluation script
└── train.py               # FDTA training script
```

---

## 📊 Benchmark Results (FDTA on Standard Datasets)

These are the published FDTA numbers for reference. Our work extends this to the theatrical domain.

### DanceTrack

| Training Data | HOTA | IDF1 | AssA | MOTA | DetA |
|---------------|------|------|------|------|------|
| train         | 71.7 | 77.2 | 63.5 | 91.3 | 81.0 |
| train+val     | 74.4 | 80.0 | 67.0 | 92.2 | 82.7 |

### SportsMOT

| Training Data | HOTA | IDF1 | AssA | MOTA | DetA |
|---------------|------|------|------|------|------|
| train         | 74.2 | 78.5 | 65.5 | 93.0 | 84.1 |

### BFT

| Training Data | HOTA | IDF1 | AssA | MOTA | DetA |
|---------------|------|------|------|------|------|
| train         | 72.2 | 84.2 | 74.5 | 78.2 | 70.1 |

---

## 🔗 Acknowledgements

This project builds on:

* [FDTA (CVPR 2026)](https://arxiv.org/abs/2512.02392) — Shao et al.
* [SAM3 / SAM3.1](https://github.com/facebookresearch/sam3) — Meta FAIR
* [Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR)
* [MOTIP](https://github.com/MCG-NJU/MOTIP)
* [TrackEval](https://github.com/JonathonLuiten/TrackEval)

---

## 📝 Citation

If you use the FDTA baseline, please cite the original paper:

```bibtex
@article{shao2025fdta,
  title={From Detection to Association: Learning Discriminative Object Embeddings for Multi-Object Tracking},
  author={Shao, Yuqing and Yang, Yuchen and Yu, Rui and Li, Weilong and Guo, Xu and Yan, Huaicheng and Wang, Wei and Sun, Xiao},
  journal={arXiv preprint arXiv:2512.02392},
  year={2025}
}
```
