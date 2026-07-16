#!/usr/bin/env python3
import argparse
import glob
import os
import subprocess
import sys
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM3 video tracking on a video clip.")
    parser.add_argument("--video", required=True, help="Path to the input MP4 video.")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save the output video.")
    parser.add_argument("--prompt", default="person", help="Text prompt to track in the video.")
    parser.add_argument("--start", type=int, default=953, help="Start time in seconds for the video clip.")
    parser.add_argument("--duration", type=int, default=120, help="Duration of the video clip in seconds.")
    parser.add_argument("--gpu", type=int, default=1, help="CUDA GPU device ID to use.")
    parser.add_argument("--version", default="sam3.1", choices=["sam3", "sam3.1"], help="SAM version (sam3 or sam3.1).")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second for output video.")
    return parser.parse_args()

def main():
    args = parse_args()

    # 1. Set GPU device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} (GPU {args.gpu})")

    # 2. Setup paths
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    # Use a unique directory for cached frames based on video, start, and duration
    cache_dir = os.path.join("datasets", "sam3_extracted", f"{video_name}_s{args.start}_d{args.duration}")
    img_dir = os.path.join(cache_dir, "img1")

    # Create directories
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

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

    # 4. Load SAM3 Video Predictor
    print(f">> Initializing SAM {args.version} video predictor...")
    from sam3.model_builder import build_sam3_predictor
    
    # We pass gpus_to_use = [0] since we set CUDA_VISIBLE_DEVICES = args.gpu, 
    # so the selected GPU becomes device 0 inside the process context.
    # Note: version "sam3.1" (multiplex) does not accept gpus_to_use.
    if args.version == "sam3":
        predictor = build_sam3_predictor(
            version=args.version,
            gpus_to_use=[0] if device == "cuda" else None,
            compile=False, # Disable compile to avoid long warm-up overhead on first run
            use_fa3=False,
        )
    else:
        predictor = build_sam3_predictor(
            version=args.version,
            compile=False, # Disable compile to avoid long warm-up overhead on first run
            use_fa3=False,
        )
    print("   Predictor initialized successfully.")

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

        # 7. Propagate tracking through the video
        print(">> Propagating tracking through the video frames...")
        outputs_per_frame = {}
        for stream_resp in predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=session_id,
        )):
            outputs_per_frame[stream_resp["frame_index"]] = stream_resp["outputs"]

        # 8. Save the visual overlay video
        out_video_path = os.path.join(
            args.out_dir, 
            f"{video_name}_{args.version}_{args.prompt.replace(' ', '_')}_{args.start}s_{args.duration}s.mp4"
        )
        print(f">> Rendering visual overlay video to {out_video_path}...")
        from sam3.visualization_utils import save_masklet_video
        save_masklet_video(
            video_frames=video_frames,
            outputs=outputs_per_frame,
            out_path=out_video_path,
            alpha=0.5,
            fps=args.fps,
        )

        # 9. Print run stats
        all_ids = set()
        total_detections = 0
        for f_idx, out in outputs_per_frame.items():
            obj_ids = out.get("out_obj_ids", [])
            all_ids.update(obj_ids)
            total_detections += len(obj_ids)
        
        print("\n" + "="*50)
        print("SAM3 TRACKING COMPLETE")
        print(f"Model Version:  {args.version}")
        print(f"Text Prompt:    {args.prompt}")
        print(f"Total Frames:   {num_frames}")
        print(f"Detections:     {total_detections}")
        print(f"Unique Tracked: {len(all_ids)}")
        print(f"Tracked IDs:    {sorted(list(all_ids))}")
        print(f"Output Video:   {out_video_path}")
        print("="*50 + "\n")

        # 9.5 Perform Stability & Geometric Motion Consistency Checks
        print(">> Performing stability and geometric motion consistency analysis...")
        
        # Get frame shape from the first image
        from PIL import Image
        with Image.open(video_frames[0]) as img:
            W_val, H_val = img.size
            frame_shape = (H_val, W_val)

        def check_geometric_motion_consistency(prev_box, curr_box, frame_shape):
            """Evaluates the physical motion continuity between two consecutive bounding boxes
            to detect identity switches or tracking drift without ground truth.
            """
            import numpy as np
            H, W = frame_shape

            # 1. Unpack coordinates
            x1_p, y1_p, x2_p, y2_p = prev_box
            x1_c, y1_c, x2_c, y2_c = curr_box

            # 2. Calculate dimensions and Areas
            w_p, h_p = (x2_p - x1_p), (y2_p - y1_p)
            w_c, h_c = (x2_c - x1_c), (y2_c - y1_c)

            area_p = max(1e-5, w_p * h_p)
            area_c = max(1e-5, w_c * h_c)

            # Area Jump Ratio Check
            area_ratio = max(area_p, area_c) / min(area_p, area_c)

            # 3. Calculate Centroids
            cx_p, cy_p = x1_p + (w_p / 2.0), y1_p + (h_p / 2.0)
            cx_c, cy_c = x1_c + (w_c / 2.0), y1_c + (h_c / 2.0)

            # Normalized Distance Check
            pixel_distance = np.sqrt((cx_c - cx_p) ** 2 + (cy_c - cy_p) ** 2)
            frame_diagonal = np.sqrt(H**2 + W**2)
            norm_distance = pixel_distance / frame_diagonal

            # 4. Aspect Ratio Distortion Check
            ar_p = w_p / max(1e-5, h_p)
            ar_c = w_c / max(1e-5, h_c)
            ar_distortion = max(ar_p, ar_c) / min(ar_p, ar_c)

            # 5. Evaluate Threshold Breaches
            is_anomaly = False
            reasons = []

            # If an object doubles/halves in size in 1/30th of a second
            if area_ratio > 2.0:
                is_anomaly = True
                reasons.append(f"Sudden Area Jump (Ratio: {area_ratio:.2f}x)")

            # If the object travels more than 10% of the entire frame diagonal instantly
            if norm_distance > 0.10:
                is_anomaly = True
                reasons.append(f"Velocity Spike (Norm Dist: {norm_distance:.4f})")

            # If the bounding box shape alters significantly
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

        # Track history per object
        from collections import defaultdict
        object_history = defaultdict(lambda: {
            "frames": [],
            "probs": [],
            "sam2_probs": [],
            "boxes": [],
            "anomalies": []
        })

        for f_idx in sorted(outputs_per_frame.keys()):
            out = outputs_per_frame[f_idx]
            obj_ids = out.get("out_obj_ids", [])
            probs = out.get("out_probs", [])
            
            # Fallback to out_probs if out_sam2_probs is not present
            if "out_sam2_probs" in out:
                sam2_probs = out["out_sam2_probs"]
            else:
                sam2_probs = probs
                
            boxes_xywh = out.get("out_boxes_xywh", [])

            for i, obj_id in enumerate(obj_ids):
                p = float(probs[i])
                sp = float(sam2_probs[i])
                box = boxes_xywh[i]
                
                # Convert normalized [x, y, w, h] to absolute [xmin, ymin, xmax, ymax]
                x, y, w, h = box
                xmin = x * W_val
                ymin = y * H_val
                xmax = (x + w) * W_val
                ymax = (y + h) * H_val
                curr_box = [xmin, ymin, xmax, ymax]

                hist = object_history[int(obj_id)]
                
                # Check geometric motion consistency with previous frame
                if len(hist["boxes"]) > 0:
                    prev_box = hist["boxes"][-1]
                    res = check_geometric_motion_consistency(prev_box, curr_box, frame_shape)
                    if res["is_anomaly"]:
                        hist["anomalies"].append({
                            "frame_index": int(f_idx),
                            "reasons": res["reasons"],
                            "metrics": res["metrics"]
                        })

                hist["frames"].append(int(f_idx))
                hist["probs"].append(p)
                hist["sam2_probs"].append(sp)
                hist["boxes"].append(curr_box)

        # 10. Compute Quantitative Metrics per object
        import numpy as np
        import json
        
        report_data = {}
        for obj_id, hist in object_history.items():
            sam2_probs_arr = np.array(hist["sam2_probs"])
            if len(sam2_probs_arr) == 0:
                continue
                
            mean_stability = float(np.mean(sam2_probs_arr))
            var_stability = float(np.var(sam2_probs_arr))
            min_stability = float(np.min(sam2_probs_arr))
            worst_idx = int(hist["frames"][np.argmin(sam2_probs_arr)])
            anomaly_count = len(hist["anomalies"])
            failure_rate = float(np.mean(sam2_probs_arr < 0.95))

            report_data[obj_id] = {
                "total_frames": len(sam2_probs_arr),
                "mean_stability": mean_stability,
                "stability_variance": var_stability,
                "min_stability": min_stability,
                "worst_frame_idx": worst_idx,
                "anomaly_count": anomaly_count,
                "failure_rate_below_0.95": failure_rate,
                "anomalies": hist["anomalies"],
                "history": {
                    "frames": hist["frames"],
                    "probs": hist["probs"],
                    "sam2_probs": hist["sam2_probs"]
                }
            }

        # Save metrics to JSON file
        json_path = os.path.join(args.out_dir, f"{video_name}_tracking_stability.json")
        with open(json_path, "w") as f:
            json.dump(report_data, f, indent=4)
        print(f">> Raw performance metrics saved to {json_path}")

        # 11. Plot and save visualization graphs
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            fig.suptitle(f"SAM 3.1 Tracking Performance Analysis (No-GT)\nVideo: {video_name} (Prompt: '{args.prompt}')", fontsize=14, fontweight='bold')

            # Left Plot: Temporal Stability Curve
            for obj_id, hist in object_history.items():
                frames = hist["frames"]
                sam2_probs = hist["sam2_probs"]
                ax1.plot(frames, sam2_probs, label=f"Object {obj_id} (Mean: {report_data[obj_id]['mean_stability']:.3f})", linewidth=1.5)
                
                # Highlight anomalies on the plot
                anomalies = hist["anomalies"]
                if len(anomalies) > 0:
                    anom_frames = [anom["frame_index"] for anom in anomalies]
                    anom_vals = [sam2_probs[frames.index(f)] for f in anom_frames]
                    ax1.scatter(anom_frames, anom_vals, color='red', marker='x', s=60, zorder=5, label=f"Obj {obj_id} Anomalies")

            ax1.set_title("Temporal Mask Stability (IOU Confidences)", fontsize=12, fontweight='semibold')
            ax1.set_xlabel("Frame Index", fontsize=10)
            ax1.set_ylabel("Stability Score", fontsize=10)
            ax1.set_ylim(-0.05, 1.05)
            ax1.grid(True, linestyle='--', alpha=0.5)
            ax1.legend(loc='lower left')

            # Right Plot: Stability Score Distribution Histogram
            all_sam2_probs = []
            for obj_id, hist in object_history.items():
                all_sam2_probs.extend(hist["sam2_probs"])
                
            if len(all_sam2_probs) > 0:
                ax2.hist(all_sam2_probs, bins=20, color='skyblue', edgecolor='black', alpha=0.7, density=True)
                ax2.axvline(np.mean(all_sam2_probs), color='red', linestyle='dashed', linewidth=1.5, label=f"Overall Mean: {np.mean(all_sam2_probs):.3f}")
                
            ax2.set_title("Stability Score Distribution Histogram", fontsize=12, fontweight='semibold')
            ax2.set_xlabel("Stability Score", fontsize=10)
            ax2.set_ylabel("Density", fontsize=10)
            ax2.grid(True, linestyle='--', alpha=0.5)
            ax2.legend()

            plt.tight_layout()
            plot_path = os.path.join(args.out_dir, f"{video_name}_tracking_stability_plots.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f">> Performance charts saved to {plot_path}")
            
        except Exception as e:
            print(f"Warning: Failed to generate visualization plots: {e}")

        # 12. Print Quantitative Performance Report
        print("\n" + "="*60)
        print("         QUANTITATIVE PERFORMANCE REPORT (NO-GT)")
        print("="*60)
        print(f"Model Version:         {args.version}")
        print(f"Text Prompt:           {args.prompt}")
        print(f"Total Video Frames:    {num_frames}")
        print(f"Total Detections:      {total_detections}")
        print(f"Unique Tracked IDs:    {sorted(list(report_data.keys()))}")
        print("-"*60)
        
        for obj_id, metrics in report_data.items():
            print(f"Object ID:             {obj_id}")
            print(f"  Tracked Frames:      {metrics['total_frames']}")
            print(f"  Mean Stability:      {metrics['mean_stability']:.4f}")
            print(f"  Stability Variance:  {metrics['stability_variance']:.4f}")
            print(f"  Minimum Stability:   {metrics['min_stability']:.4f} (At Frame {metrics['worst_frame_idx']})")
            print(f"  Geometric Anomalies: {metrics['anomaly_count']}")
            print(f"  Failure Rate (<0.95): {metrics['failure_rate_below_0.95']*100:.2f}%")
            if metrics['anomaly_count'] > 0:
                print("  Flagged Anomalies:")
                for anom in metrics['anomalies'][:3]:
                    print(f"    * Frame {anom['frame_index']}: {', '.join(anom['reasons'])}")
                if metrics['anomaly_count'] > 3:
                    print(f"    * ... and {metrics['anomaly_count'] - 3} more.")
            print("-"*60)
            
        print("Output Video Path:     " + out_video_path)
        print("="*60 + "\n")

    finally:
        # 10. Close session to release resources
        print(">> Closing session and releasing GPU memory...")
        predictor.handle_request(dict(
            type="close_session",
            session_id=session_id,
        ))
        predictor.shutdown()
        print("   Session closed.")

if __name__ == "__main__":
    main()
