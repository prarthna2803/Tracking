#!/usr/bin/env python3
import argparse
import glob
import os
import subprocess
import sys
import time
import cv2

def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM3 video tracking on a video clip and save results in MOT format.")
    parser.add_argument("--video", required=True, help="Path to the input MP4 video.")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save the output video.")
    parser.add_argument("--prompt", default="person", help="Text prompt to track in the video.")
    parser.add_argument("--start", type=int, default=953, help="Start time in seconds for the video clip.")
    parser.add_argument("--duration", type=int, default=120, help="Duration of the video clip in seconds.")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA GPU device ID to use.")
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

        # 8. Save the MOT-format tracking text file
        out_txt_path = os.path.join(
            args.out_dir, 
            f"{video_name}_{args.version}_{args.prompt.replace(' ', '_')}_{args.start}s_{args.duration}s_mot.txt"
        )
        print(f">> Saving MOT tracking results to {out_txt_path}...")
        
        # Get frame dimensions from the first frame to convert relative boxes to absolute
        first_img = cv2.imread(video_frames[0])
        if first_img is None:
            print(f"Error: Could not read frame image at {video_frames[0]} using OpenCV.")
            sys.exit(1)
        height, width = first_img.shape[:2]
        
        with open(out_txt_path, "w") as f_mot:
            # We sort frame indices to write in sequential order (1-indexed frames for MOT challenge format)
            for f_idx in sorted(outputs_per_frame.keys()):
                frame_id_mot = f_idx + 1
                outputs = outputs_per_frame[f_idx]
                out_obj_ids = outputs.get("out_obj_ids", [])
                out_boxes_xywh = outputs.get("out_boxes_xywh", [])
                out_probs = outputs.get("out_probs", [])
                
                n_objs = len(out_obj_ids)
                for i in range(n_objs):
                    obj_id = int(out_obj_ids[i])
                    box = out_boxes_xywh[i]
                    prob = float(out_probs[i]) if (out_probs is not None and i < len(out_probs) and out_probs[i] is not None) else 1.0
                    
                    x_rel, y_rel, w_rel, h_rel = box
                    x_abs = x_rel * width
                    y_abs = y_rel * height
                    w_abs = w_rel * width
                    h_abs = h_rel * height
                    
                    # Write in standard MOT format:
                    # <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, -1, -1, -1
                    f_mot.write(f"{frame_id_mot},{obj_id},{x_abs:.2f},{y_abs:.2f},{w_abs:.2f},{h_abs:.2f},{prob:.4f},-1,-1,-1\n")
        print(f"   MOT tracking results saved to {out_txt_path}")

        # 9. Save the visual overlay video
        out_video_path = os.path.join(
            args.out_dir, 
            f"{video_name}_{args.version}_{args.prompt.replace(' ', '_')}_{args.start}s_{args.duration}s_mot.mp4"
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

        # 10. Print run stats
        all_ids = set()
        total_detections = 0
        for f_idx, out in outputs_per_frame.items():
            obj_ids = out.get("out_obj_ids", [])
            all_ids.update(obj_ids)
            total_detections += len(obj_ids)
        
        print("\n" + "="*50)
        print("SAM3 MOT TRACKING COMPLETE")
        print(f"Model Version:  {args.version}")
        print(f"Text Prompt:    {args.prompt}")
        print(f"Total Frames:   {num_frames}")
        print(f"Detections:     {total_detections}")
        print(f"Unique Tracked: {len(all_ids)}")
        print(f"Tracked IDs:    {sorted(list(all_ids))}")
        print(f"Output TXT:     {out_txt_path}")
        print(f"Output Video:   {out_video_path}")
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
