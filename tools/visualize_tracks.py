"""Overlay MOT tracker results onto frames and render a video.

Usage:
  python tools/visualize_tracks.py \
    --frames datasets/DanceTrack/test/all_my_sons/img1 \
    --tracks outputs/submit/default/DanceTrack/test/DanceTrack/tracker/all_my_sons.txt \
    --out outputs/all_my_sons_tracked.mp4 --fps 24
"""
import argparse
import os
from collections import defaultdict

import cv2


def color_for_id(i):
    # Deterministic, well-spread BGR color per track id.
    import colorsys
    h = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="dir of img1/*.jpg (1-indexed)")
    ap.add_argument("--tracks", required=True, help="MOT-format tracker .txt")
    ap.add_argument("--out", required=True, help="output .mp4 path")
    ap.add_argument("--fps", type=float, default=24.0)
    args = ap.parse_args()

    # frame_id -> list of (id, x, y, w, h)
    per_frame = defaultdict(list)
    with open(args.tracks) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            fid, tid = int(p[0]), int(p[1])
            x, y, w, h = map(float, p[2:6])
            per_frame[fid].append((tid, x, y, w, h))

    frame_files = sorted(os.listdir(args.frames))
    assert frame_files, f"no frames in {args.frames}"
    first = cv2.imread(os.path.join(args.frames, frame_files[0]))
    H, W = first.shape[:2]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))

    for idx, fname in enumerate(frame_files, start=1):  # frames are 1-indexed
        img = cv2.imread(os.path.join(args.frames, fname))
        for tid, x, y, w, h in per_frame.get(idx, []):
            c = color_for_id(tid)
            p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(img, p1, p2, c, 2)
            label = f"{tid}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw + 2, p1[1]), c, -1)
            cv2.putText(img, label, (p1[0] + 1, p1[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {idx}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        vw.write(img)

    vw.release()
    print(f"wrote {args.out}  ({len(frame_files)} frames, {W}x{H} @ {args.fps}fps)")


if __name__ == "__main__":
    main()
