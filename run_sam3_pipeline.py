#!/usr/bin/env python3
import argparse
import glob
import os
import subprocess
import sys
import time
import json
import numpy as np
import cv2

def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM3 video tracking with modular writers saving structured outputs.")
    parser.add_argument("--video", required=True, help="Path to the input MP4 video.")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save output runs.")
    parser.add_argument("--prompt", default="person", help="Text prompt to track in the video.")
    parser.add_argument("--start", type=int, default=953, help="Start time in seconds for the video clip.")
    parser.add_argument("--duration", type=int, default=120, help="Duration of the video clip in seconds.")
    parser.add_argument("--gpu", type=int, default=1, help="CUDA GPU device ID to use.")
    parser.add_argument("--version", default="sam3.1", choices=["sam3", "sam3.1"], help="SAM version (sam3 or sam3.1).")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second for output video.")
    parser.add_argument("--multiplex-count", type=int, default=16, help="Multiplex count for SAM 3.1.")
    return parser.parse_args()

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
    except Exception:
        return None

def mask_to_rle(binary_mask):
    """
    Convert a binary mask (H, W) to COCO RLE format.
    binary_mask: np.ndarray of shape (H, W) and dtype bool.
    Returns: dict with "size" and "counts" keys.
    """
    h, w = binary_mask.shape
    # Flatten in Fortran order (column-major)
    flat = binary_mask.reshape(-1, order='F')
    
    # Run length encoding
    diff = np.diff(flat.astype(np.int8))
    change_indices = np.where(diff != 0)[0] + 1
    
    indices = np.concatenate([[0], change_indices, [len(flat)]])
    lengths = np.diff(indices)
    
    runs = []
    if len(flat) > 0 and flat[0]:
        runs.append(0)
        
    runs.extend(lengths.tolist())
    
    return {
        "size": [int(h), int(w)],
        "counts": [int(r) for r in runs]
    }

class MOTWriter:
    def __init__(self, filepath, height, width):
        self.filepath = filepath
        self.height = height
        self.width = width
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        self.f = open(self.filepath, "w")

    def write(self, frame_idx, outputs):
        frame_id_mot = frame_idx + 1
        out_obj_ids = outputs.get("out_obj_ids", [])
        out_boxes_xywh = outputs.get("out_boxes_xywh", [])
        out_probs = outputs.get("out_probs", [])
        
        n_objs = len(out_obj_ids)
        for i in range(n_objs):
            obj_id = int(out_obj_ids[i])
            box = out_boxes_xywh[i]
            prob = float(out_probs[i]) if (out_probs is not None and i < len(out_probs) and out_probs[i] is not None) else 1.0
            
            x_rel, y_rel, w_rel, h_rel = box
            x_abs = x_rel * self.width
            y_abs = y_rel * self.height
            w_abs = w_rel * self.width
            h_abs = h_rel * self.height
            
            # MOT challenge format:
            # frame, id, left, top, width, height, conf, class_id (-1), visibility (-1), -1
            self.f.write(f"{frame_id_mot},{obj_id},{x_abs:.2f},{y_abs:.2f},{w_abs:.2f},{h_abs:.2f},{prob:.4f},-1,-1,-1\n")

    def close(self):
        if not self.f.closed:
            self.f.close()

class MaskWriter:
    def __init__(self, filepath):
        self.filepath = filepath
        self.masks_dict = {}
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

    def write(self, frame_idx, outputs):
        frame_id_mot = frame_idx + 1
        out_obj_ids = outputs.get("out_obj_ids", [])
        out_binary_masks = outputs.get("out_binary_masks", [])
        
        frame_masks = {}
        for i, obj_id in enumerate(out_obj_ids):
            if i < len(out_binary_masks):
                mask = out_binary_masks[i]
                rle = mask_to_rle(mask)
                frame_masks[str(int(obj_id))] = rle
                
        if frame_masks:
            self.masks_dict[str(frame_id_mot)] = frame_masks

    def close(self):
        with open(self.filepath, "w") as f:
            json.dump(self.masks_dict, f)


class EmbeddingWriter:
    def __init__(self, filepath, predictor, session_id):
        self.filepath = filepath
        self.predictor = predictor
        self.session_id = session_id
        self.embeddings_dict = {}
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

    def write(self, frame_idx, outputs):
        try:
            session = self.predictor._get_session(self.session_id)
            inference_state = session["state"]
            
            states = inference_state.get("tracker_inference_states", [])
            if not states:
                states = inference_state.get("sam2_inference_states", [])
                
            out_obj_ids = outputs.get("out_obj_ids", [])
            
            for state in states:
                obj_id_to_idx = state.get("obj_id_to_idx", {})
                output_dict = state.get("output_dict", {})
                
                cond_outs = output_dict.get("cond_frame_outputs", {})
                non_cond_outs = output_dict.get("non_cond_frame_outputs", {})
                
                frame_out = cond_outs.get(frame_idx, non_cond_outs.get(frame_idx, None))
                if frame_out is not None and "obj_ptr" in frame_out:
                    obj_ptr = frame_out["obj_ptr"]
                    for obj_id in out_obj_ids:
                        obj_id_int = int(obj_id)
                        obj_idx = obj_id_to_idx.get(obj_id_int, None)
                        if obj_idx is not None:
                            if len(obj_ptr.shape) == 3:  # (num_buckets, multiplex_count, hidden_dim)
                                bucket_idx = obj_idx // obj_ptr.shape[1]
                                slot_idx = obj_idx % obj_ptr.shape[1]
                                if bucket_idx < obj_ptr.shape[0] and slot_idx < obj_ptr.shape[1]:
                                    emb = obj_ptr[bucket_idx, slot_idx]
                                else:
                                    continue
                            elif len(obj_ptr.shape) == 2:  # (num_objects, hidden_dim)
                                if obj_idx < obj_ptr.shape[0]:
                                    emb = obj_ptr[obj_idx]
                                else:
                                    continue
                            else:
                                continue
                                
                            if hasattr(emb, "detach"):
                                emb = emb.detach().float().cpu().numpy()
                            self.embeddings_dict[(frame_idx + 1, obj_id_int)] = emb

        except Exception:
            pass



    def close(self):
        if self.embeddings_dict:
            np.save(self.filepath, self.embeddings_dict, allow_pickle=True)

def _extract_iou_score_from_sam2_states(inference_state, frame_idx, obj_id_int):
    """
    Extract the predicted IoU quality score for a given object+frame from the SAM2
    tracker's per-object output dict (output_dict_per_obj).

    Navigation path:
      inference_state["sam2_inference_states"]  (list of per-bucket SAM2 states)
        → state["obj_id_to_idx"][obj_id]        (int index within the bucket)
        → state["output_dict_per_obj"][obj_idx] (per-obj dict keyed by storage type)
          → ["non_cond_frame_outputs"][frame_idx]["iou_score"]   (1×1 tensor)

    Shape note: by the time iou_score reaches output_dict_per_obj it has already been
    reduced to (1, 1) by the tracker (multistep_pred_ious[-1].max(-1)[0]).
    Despite being max-reduced over mask candidates, this IS the model's committed
    IoU-quality estimate (not the binary presence probability) and will show genuine
    per-frame variation on occluded or uncertain frames.

    Returns a float score in [0, 1], or None if unavailable.
    """
    try:
        for sam2_state in inference_state.get("sam2_inference_states", []):
            obj_id_to_idx = sam2_state.get("obj_id_to_idx", {})
            obj_idx = obj_id_to_idx.get(obj_id_int, None)
            if obj_idx is None:
                continue
            output_dict_per_obj = sam2_state.get("output_dict_per_obj", {})
            obj_output_dict = output_dict_per_obj.get(obj_idx, None)
            if obj_output_dict is None:
                continue
            # Check non-cond first (propagation outputs), then cond (prompt frame)
            for storage_key in ("non_cond_frame_outputs", "cond_frame_outputs"):
                frame_out = obj_output_dict.get(storage_key, {}).get(frame_idx, None)
                if frame_out is None:
                    continue
                iou_tensor = frame_out.get("iou_score", None)
                if iou_tensor is None:
                    continue
                # iou_score shape is (1, 1) after max-reduction in the tracker.
                # .mean() is safe for any shape (1×1 → scalar, 1×K → mean over K).
                val = iou_tensor.float().mean().item()
                return max(0.0, min(1.0, val))
    except Exception:
        pass
    return None


class ScoreWriter:
    def __init__(self, filepath, predictor, session_id):
        self.filepath = filepath
        self.predictor = predictor
        self.session_id = session_id
        self.scores_dict = {}
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

    def write(self, frame_idx, outputs):
        frame_id_mot = frame_idx + 1
        out_obj_ids = outputs.get("out_obj_ids", [])

        for i, obj_id in enumerate(out_obj_ids):
            obj_id_int = int(obj_id)
            score = None
            try:
                session = self.predictor._get_session(self.session_id)
                inference_state = session["state"]

                # PRIMARY: IoU quality score from SAM2 per-object output dict.
                # This IS the model's committed IoU-quality estimate — NOT the binary
                # presence probability (which saturates at ~1.0). The score shows genuine
                # per-frame drops during occlusion/drift, giving a continuous quality signal.
                score = _extract_iou_score_from_sam2_states(inference_state, frame_idx, obj_id_int)

                # SECONDARY FALLBACK: presence probability from tracker_metadata
                # (sigmoid of object_score_logits — saturates at ~1.0 for present objects;
                # kept as last resort if the per-state dict lookup fails)
                if score is None:
                    tracker_metadata = inference_state.get("tracker_metadata", {})
                    scores_fw = tracker_metadata.get("obj_id_to_sam2_score_frame_wise", {})
                    if frame_idx in scores_fw:
                        val = scores_fw[frame_idx].get(obj_id_int,
                              scores_fw[frame_idx].get(str(obj_id_int), None))
                        if val is not None:
                            score = float(val)

            except Exception:
                pass

            # LAST RESORT: output presence prob from propagation outputs
            if score is None:
                out_sam2_probs = outputs.get("out_sam2_probs", None)
                if out_sam2_probs is None:
                    out_sam2_probs = outputs.get("out_probs", [])
                if i < len(out_sam2_probs):
                    score = float(out_sam2_probs[i])

            if score is not None:
                score = max(0.0, min(1.0, score))
                self.scores_dict[(frame_id_mot, obj_id_int)] = score

    def close(self):
        if self.scores_dict:
            np.save(self.filepath, self.scores_dict, allow_pickle=True)


class VisualizationWriter:
    def __init__(self, filepath, video_frames, fps=24, alpha=0.5):
        self.filepath = filepath
        self.video_frames = video_frames
        self.fps = fps
        self.alpha = alpha
        self.outputs_per_frame = {}
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

    def write(self, frame_idx, outputs):
        self.outputs_per_frame[frame_idx] = outputs

    def close(self):
        from sam3.visualization_utils import save_masklet_video
        save_masklet_video(
            video_frames=self.video_frames,
            outputs=self.outputs_per_frame,
            out_path=self.filepath,
            alpha=self.alpha,
            fps=self.fps,
        )

class PlotWriter:
    def __init__(self, run_dir, video_name, height, width, predictor, session_id):
        self.run_dir = run_dir
        self.video_name = video_name
        self.height = height
        self.width = width
        self.frame_shape = (height, width)
        self.predictor = predictor
        self.session_id = session_id
        self.object_history = {}
        
    def write(self, frame_idx, outputs):
        out_obj_ids = outputs.get("out_obj_ids", [])
        probs = outputs.get("out_probs", [])  # detection/presence score
        out_sam2_probs_arr = outputs.get("out_sam2_probs", None)  # tracker presence prob
        boxes_xywh = outputs.get("out_boxes_xywh", [])

        for i, obj_id in enumerate(out_obj_ids):
            obj_id_int = int(obj_id)
            if obj_id_int not in self.object_history:
                self.object_history[obj_id_int] = {
                    "frames": [],
                    "probs": [],          # detection/presence probability (may saturate)
                    "sam2_probs": [],     # mean IoU over mask candidates (continuous)
                    "presence_probs": [], # tracker presence probability (for comparison)
                    "boxes": [],
                    "anomalies": []
                }

            p = float(probs[i]) if (probs is not None and i < len(probs) and probs[i] is not None) else 1.0

            # Presence probability from tracker (out_sam2_probs = object_score_logits.sigmoid())
            # This is expected to saturate at ~1.0 for confidently-tracked objects — keep for
            # comparison/reference but do NOT use as the primary stability metric.
            pp = 1.0
            if out_sam2_probs_arr is not None and i < len(out_sam2_probs_arr):
                pp = float(out_sam2_probs_arr[i])

            # PRIMARY STABILITY SCORE: IoU quality from SAM2 per-object output dict.
            # This is the model's committed IoU-quality estimate (not presence probability).
            # Shows genuine per-frame variation during occlusion/tracking drift.
            sp = None
            try:
                session = self.predictor._get_session(self.session_id)
                inference_state = session["state"]
                sp = _extract_iou_score_from_sam2_states(inference_state, frame_idx, obj_id_int)

                # FALLBACK: presence probability from tracker_metadata (known to saturate)
                if sp is None:
                    tracker_metadata = inference_state.get("tracker_metadata", {})
                    scores_fw = tracker_metadata.get("obj_id_to_sam2_score_frame_wise", {})
                    if frame_idx in scores_fw:
                        val = scores_fw[frame_idx].get(obj_id_int,
                              scores_fw[frame_idx].get(str(obj_id_int), None))
                        if val is not None:
                            sp = float(val)
            except Exception:
                pass

            if sp is None:
                # Last resort: use output presence prob (known to saturate)
                sp = pp

            sp = max(0.0, min(1.0, sp))
            box = boxes_xywh[i]

            
            x, y, w, h = box
            xmin = x * self.width
            ymin = y * self.height
            xmax = (x + w) * self.width
            ymax = (y + h) * self.height
            curr_box = [xmin, ymin, xmax, ymax]
            
            hist = self.object_history[obj_id_int]
            
            if len(hist["boxes"]) > 0:
                prev_box = hist["boxes"][-1]
                res = self.check_geometric_motion_consistency(prev_box, curr_box)
                if res["is_anomaly"]:
                    hist["anomalies"].append({
                        "frame_index": int(frame_idx),
                        "reasons": res["reasons"],
                        "metrics": res["metrics"]
                    })
                    
            hist["frames"].append(int(frame_idx))
            hist["probs"].append(p)
            hist["sam2_probs"].append(sp)
            hist["presence_probs"].append(pp)
            hist["boxes"].append(curr_box)
            
    def check_geometric_motion_consistency(self, prev_box, curr_box):
        H, W = self.frame_shape
        x1_p, y1_p, x2_p, y2_p = prev_box
        x1_c, y1_c, x2_c, y2_c = curr_box

        w_p, h_p = (x2_p - x1_p), (y2_p - y1_p)
        w_c, h_c = (x2_c - x1_c), (y2_c - y1_c)

        area_p = max(1e-5, w_p * h_p)
        area_c = max(1e-5, w_c * h_c)

        area_ratio = max(area_p, area_c) / min(area_p, area_c)

        cx_p, cy_p = x1_p + (w_p / 2.0), y1_p + (h_p / 2.0)
        cx_c, cy_c = x1_c + (w_c / 2.0), y1_c + (h_c / 2.0)

        pixel_distance = np.sqrt((cx_c - cx_p) ** 2 + (cy_c - cy_p) ** 2)
        frame_diagonal = np.sqrt(H**2 + W**2)
        norm_distance = pixel_distance / frame_diagonal

        ar_p = w_p / max(1e-5, h_p)
        ar_c = w_c / max(1e-5, h_c)
        ar_distortion = max(ar_p, ar_c) / min(ar_p, ar_c)

        is_anomaly = False
        reasons = []

        if area_ratio > 2.0:
            is_anomaly = True
            reasons.append(f"Sudden Area Jump (Ratio: {area_ratio:.2f}x)")

        if norm_distance > 0.10:
            is_anomaly = True
            reasons.append(f"Velocity Spike (Norm Dist: {norm_distance:.4f})")

        if ar_distortion > 1.5:
            is_anomaly = True
            reasons.append(f"Aspect Ratio Warp (Distortion: {ar_distortion:.2f}x)")

        return {
            "is_anomaly": is_anomaly,
            "reasons": reasons,
            "metrics": {
                "area_ratio": float(area_ratio),
                "normalized_distance": float(norm_distance),
                "aspect_ratio_distortion": float(ar_distortion),
            },
        }
        
    def close(self):
        report_data = {}
        for obj_id, hist in self.object_history.items():
            sam2_probs_arr = np.array(hist["sam2_probs"])  # mean IoU over candidates
            presence_arr = np.array(hist.get("presence_probs", hist["probs"]))
            if len(sam2_probs_arr) == 0:
                continue

            mean_stability = float(np.mean(sam2_probs_arr))
            var_stability = float(np.var(sam2_probs_arr))
            min_stability = float(np.min(sam2_probs_arr))
            worst_idx = int(hist["frames"][np.argmin(sam2_probs_arr)])
            anomaly_count = len(hist["anomalies"])
            # Failure rate: use a threshold appropriate for mean-IoU (not presence prob)
            # Typical SAM2 mean IoU for good tracks is ~0.80-0.95; flag below 0.80
            failure_rate = float(np.mean(sam2_probs_arr < 0.80))

            report_data[obj_id] = {
                "total_frames": len(sam2_probs_arr),
                "mean_iou_stability": mean_stability,
                "stability_variance": var_stability,
                "min_iou_stability": min_stability,
                "worst_frame_idx": worst_idx,
                "anomaly_count": anomaly_count,
                "failure_rate_below_0.80": failure_rate,
                "mean_presence_prob": float(np.mean(presence_arr)),
                "anomalies": hist["anomalies"],
                "history": {
                    "frames": hist["frames"],
                    "probs": hist["probs"],
                    "sam2_probs": hist["sam2_probs"],
                    "presence_probs": hist.get("presence_probs", [])
                }
            }

        # Save metrics to JSON file
        json_path = os.path.join(self.run_dir, f"{self.video_name}_tracking_stability.json")
        with open(json_path, "w") as f:
            json.dump(report_data, f, indent=4)
        print(f"   Raw performance metrics saved to {json_path}")

        # Plot and save visualization graphs
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(22, 6))
            ax1, ax2, ax3 = axes

            # Extract num_masks from video_name suffix if present (e.g., "video_8")
            num_masks_label = ""
            parts = self.video_name.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                num_masks_label = f" | num_masks={parts[1]}"

            fig.suptitle(
                f"SAM3 Tracking Analysis (No-GT){num_masks_label}\nVideo: {self.video_name}",
                fontsize=13, fontweight='bold'
            )

            colors = plt.cm.tab10.colors

            # ── Left: Temporal Mean-IoU Stability Curve ──────────────────────
            for ci, (obj_id, hist) in enumerate(self.object_history.items()):
                color = colors[ci % len(colors)]
                frames = hist["frames"]
                sam2_probs = hist["sam2_probs"]
                mean_v = report_data[obj_id]['mean_iou_stability']
                ax1.plot(frames, sam2_probs,
                         label=f"Obj {obj_id} (μ={mean_v:.3f})",
                         linewidth=1.5, color=color)

                # Highlight geometric anomalies
                anomalies = hist["anomalies"]
                if anomalies:
                    anom_frames = [a["frame_index"] for a in anomalies]
                    anom_vals = []
                    for f in anom_frames:
                        try:
                            anom_vals.append(sam2_probs[frames.index(f)])
                        except ValueError:
                            pass
                    if anom_vals:
                        ax1.scatter(anom_frames[:len(anom_vals)], anom_vals,
                                    color='red', marker='x', s=60, zorder=5)

            ax1.axhline(0.80, color='orange', linestyle='--', linewidth=1,
                        alpha=0.7, label="Failure threshold (0.80)")
            ax1.set_title("Mean IoU Stability over Time", fontsize=11, fontweight='semibold')
            ax1.set_xlabel("Frame Index", fontsize=10)
            ax1.set_ylabel("Mean IoU Score (over mask candidates)", fontsize=10)
            ax1.set_ylim(-0.05, 1.05)
            ax1.grid(True, linestyle='--', alpha=0.5)
            ax1.legend(loc='lower left', fontsize=8)

            # ── Middle: Mean-IoU Distribution Histogram ───────────────────────
            all_sam2_probs = []
            for hist in self.object_history.values():
                all_sam2_probs.extend(hist["sam2_probs"])

            if all_sam2_probs:
                overall_mean = np.mean(all_sam2_probs)
                overall_std = np.std(all_sam2_probs)
                # Use 50 bins to reveal the actual distribution shape
                ax2.hist(all_sam2_probs, bins=50, color='steelblue',
                         edgecolor='white', alpha=0.85)
                ax2.axvline(overall_mean, color='red', linestyle='--', linewidth=1.5,
                            label=f"Mean={overall_mean:.3f}")
                ax2.axvline(overall_mean - overall_std, color='orange',
                            linestyle=':', linewidth=1, label=f"±1σ ({overall_std:.3f})")
                ax2.axvline(overall_mean + overall_std, color='orange',
                            linestyle=':', linewidth=1)
                # Annotate % of frames exactly at 1.0 — if still >5%, warn
                pct_at_one = 100.0 * np.mean(np.array(all_sam2_probs) >= 1.0 - 1e-6)
                ax2.set_title(
                    f"Mean-IoU Distribution\n(n={len(all_sam2_probs)} frames; {pct_at_one:.1f}% at ceiling)",
                    fontsize=11, fontweight='semibold'
                )
                ax2.legend(fontsize=9)

            ax2.set_xlabel("Mean IoU Score", fontsize=10)
            ax2.set_ylabel("Frame Count", fontsize=10)
            ax2.grid(True, linestyle='--', alpha=0.5)

            # ── Right: Presence Probability (reference — expected to saturate) ─
            all_presence = []
            for hist in self.object_history.values():
                all_presence.extend(hist.get("presence_probs", []))

            if all_presence:
                pres_mean = np.mean(all_presence)
                ax3.hist(all_presence, bins=50, color='mediumseagreen',
                         edgecolor='white', alpha=0.85)
                ax3.axvline(pres_mean, color='red', linestyle='--', linewidth=1.5,
                            label=f"Mean={pres_mean:.3f}")
                pct_at_one_pres = 100.0 * np.mean(np.array(all_presence) >= 1.0 - 1e-6)
                ax3.set_title(
                    f"Presence Probability Distribution\n"
                    f"(object_score_logits.sigmoid(); {pct_at_one_pres:.1f}% at ceiling — expected)",
                    fontsize=10, fontweight='semibold'
                )
                ax3.legend(fontsize=9)

            ax3.set_xlabel("Presence Probability", fontsize=10)
            ax3.set_ylabel("Frame Count", fontsize=10)
            ax3.grid(True, linestyle='--', alpha=0.5)

            plt.tight_layout()
            plot_path = os.path.join(self.run_dir, f"{self.video_name}_tracking_stability_plots.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"   Performance charts saved to {plot_path}")

        except Exception as e:
            import traceback
            print(f"Warning: Failed to generate visualization plots: {e}")
            traceback.print_exc()

def main():
    args = parse_args()

    # 1. Set GPU device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} (GPU {args.gpu})")

    # 2. Setup paths
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    cache_dir = os.path.join("datasets", "sam3_extracted", f"{video_name}_s{args.start}_d{args.duration}")
    img_dir = os.path.join(cache_dir, "img1")

    # Create run_name folder structure
    run_name = f"{video_name}_{args.version}_m{args.multiplex_count}_{args.prompt.replace(' ', '_')}_{args.start}s_{args.duration}s"
    run_dir = os.path.join(args.out_dir, run_name)

    
    tracks_dir = os.path.join(run_dir, "tracks")
    masks_dir = os.path.join(run_dir, "masks")

    embeddings_dir = os.path.join(run_dir, "embeddings")
    scores_dir = os.path.join(run_dir, "scores")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(tracks_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)
    os.makedirs(scores_dir, exist_ok=True)

    # 3. Extract frames with ffmpeg if they don't already exist
    existing_frames = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".jpg")]
    if not existing_frames:
        print(f">> Extracting {args.duration}s from {args.start}s of {args.video}...")
        ffmpeg_cmd = [
            "ffmpeg", "-loglevel", "error", "-y",
            "-ss", str(args.start),
            "-t", str(args.duration),
            "-i", args.video,
            "-start_number", "1",
            "-qscale:v", "2",
            os.path.join(img_dir, "%08d.jpg")
        ]
        subprocess.run(ffmpeg_cmd, check=True)
        print("   Extraction complete.")
        existing_frames = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".jpg")]
    else:
        print(f">> Found {len(existing_frames)} existing frames in {img_dir}. Skipping extraction.")

    # Get sorted frame list
    video_frames = sorted(existing_frames)
    num_frames = len(video_frames)
    if num_frames == 0:
        print(f"Error: No frames extracted or found in {img_dir}")
        sys.exit(1)
    print(f"Total frames to process: {num_frames}")

    # Read dimensions of the first frame
    first_img = cv2.imread(video_frames[0])
    if first_img is None:
        print(f"Error: Could not read frame image at {video_frames[0]} using OpenCV.")
        sys.exit(1)
    height, width = first_img.shape[:2]

    # 4. Load SAM3 Video Predictor
    print(f">> Initializing SAM {args.version} video predictor...")
    from sam3.model_builder import build_sam3_predictor
    
    if args.version == "sam3":
        predictor = build_sam3_predictor(
            version=args.version,
            gpus_to_use=[0] if device == "cuda" else None,
            compile=False,
            use_fa3=False,
        )
    else:
        predictor = build_sam3_predictor(
            version=args.version,
            compile=False,
            use_fa3=False,
        )
    print("   Predictor initialized successfully.")

    # Vary the number of conditioning mask memories kept in attention bank ("num mask")
    # by dynamically updating the tracker model configuration at runtime.
    try:
        target_model = None
        if hasattr(predictor, "tracker") and hasattr(predictor.tracker, "tracker"):
            target_model = predictor.tracker.tracker
        elif hasattr(predictor, "tracker"):
            target_model = predictor.tracker
        elif hasattr(predictor, "model"):
            target_model = predictor.model

        if target_model is not None:
            target_model.num_maskmem = args.multiplex_count
            target_model.max_cond_frames_in_attn = min(4, args.multiplex_count)
            print(f"   [Dynamic Config] Updated target_model.num_maskmem = {target_model.num_maskmem}")
            print(f"   [Dynamic Config] Updated target_model.max_cond_frames_in_attn = {target_model.max_cond_frames_in_attn}")
    except Exception as e:
        print(f"Warning: Failed to dynamically adjust tracker memory mask parameters: {e}")



    # 5. Stateful tracking session
    print(">> Starting video tracking session...")
    response = predictor.handle_request(dict(
        type="start_session",
        resource_path=img_dir,
        offload_video_to_cpu=True,
    ))
    session_id = response["session_id"]
    print(f"   Session ID: {session_id}")

    try:
        # 6. Add text prompt on frame 0
        print(f">> Adding text prompt '{args.prompt}' on frame 0...")
        predictor.handle_request(dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=0,
            text=args.prompt,
        ))

        # 7. Initialize writers
        mot_writer = MOTWriter(os.path.join(tracks_dir, f"{video_name}_{args.multiplex_count}.txt"), height, width)
        mask_writer = MaskWriter(os.path.join(masks_dir, f"{video_name}_{args.multiplex_count}.json"))

        embedding_writer = EmbeddingWriter(os.path.join(embeddings_dir, f"{video_name}_{args.multiplex_count}.npy"), predictor, session_id)
        score_writer = ScoreWriter(os.path.join(scores_dir, f"{video_name}_{args.multiplex_count}.npy"), predictor, session_id)
        vis_writer = VisualizationWriter(os.path.join(run_dir, f"visualization_{args.multiplex_count}.mp4"), video_frames, fps=args.fps)
        plot_writer = PlotWriter(run_dir, f"{video_name}_{args.multiplex_count}", height, width, predictor, session_id)


        # 8. Propagate tracking through the video
        print(">> Propagating tracking through the video frames...")
        for stream_resp in predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=session_id,
        )):
            frame_idx = stream_resp["frame_index"]
            outputs = stream_resp["outputs"]

            # Dispatch outputs to the writers
            mot_writer.write(frame_idx, outputs)
            mask_writer.write(frame_idx, outputs)
            embedding_writer.write(frame_idx, outputs)
            score_writer.write(frame_idx, outputs)
            vis_writer.write(frame_idx, outputs)
            plot_writer.write(frame_idx, outputs)

        # 9. Close and finalize writers
        print(">> Finalizing and saving output files...")
        mot_writer.close()
        mask_writer.close()
        embedding_writer.close()
        score_writer.close()
        vis_writer.close()
        plot_writer.close()


        # 10. Save metadata
        metadata_path = os.path.join(run_dir, "metadata.json")
        metadata = {
            "video_name": video_name,
            "FPS": args.fps,
            "frame_size": [width, height],
            "SAM3_checkpoint": args.version,
            "config": {
                "version": args.version,
                "prompt": args.prompt,
                "start": args.start,
                "duration": args.duration
            },
            "inference_parameters": {
                "video": args.video,
                "out_dir": args.out_dir,
                "prompt": args.prompt,
                "start": args.start,
                "duration": args.duration,
                "gpu": args.gpu,
                "version": args.version,
                "fps": args.fps
            },
            "date_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": get_git_commit()
        }
        with open(metadata_path, "w") as f_meta:
            json.dump(metadata, f_meta, indent=4)
        print(f"   Metadata saved to {metadata_path}")

        print("\n" + "="*50)
        print("SAM3 MODULAR PIPELINE RUN COMPLETE")
        print(f"Output Directory: {run_dir}")
        print("="*50 + "\n")

    finally:
        # 11. Close session to release resources
        print(">> Closing session and releasing GPU memory...")
        predictor.handle_request(dict(
            type="close_session",
            session_id=session_id,
        ))
        predictor.shutdown()
        print("   Session closed.")

if __name__ == "__main__":
    main()
