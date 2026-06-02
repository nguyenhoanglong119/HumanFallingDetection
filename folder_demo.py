"""
batch_demo.py
-------------
Chạy demo_video pipeline trên toàn bộ video trong 1 folder.

Usage:
    python3 batch_demo.py --indir /path/to/videos --weights model.pt
    python3 batch_demo.py --indir /path/to/videos --weights model.pt --outdir /path/to/output
"""

import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from collections import deque

sys.path.insert(0, str(Path(__file__).parent))

from pose import DEFAULT_POSE_MODEL_SIZE, PoseEstimator, PoseEstimatorConfig, SKELETON_PAIRS
from gcn import MAX_FRAMES
from infer import FallDetector, majority_vote_history_frames

COLOR_NORMAL  = (0, 200, 0)
COLOR_FALLING = (0, 0, 255)
COLOR_LYING   = (0, 165, 255)
COLOR_JOINT   = (255, 255, 0)

LABEL_MAP = {0: "NORMAL", 1: "FALLING", 2: "LYING"}
COLOR_MAP  = {0: COLOR_NORMAL, 1: COLOR_FALLING, 2: COLOR_LYING}


def draw_skeleton(frame, kpts_norm, width, height, color):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    for p1_idx, p2_idx in SKELETON_PAIRS:
        p1, p2 = kpts_px[p1_idx], kpts_px[p2_idx]
        if p1[2] == 0 or p2[2] == 0:
            continue
        if (int(p1[0]) == 0 and int(p1[1]) == 0) or \
           (int(p2[0]) == 0 and int(p2[1]) == 0):
            continue
        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                 color, thickness=2)
    for kpt in kpts_px:
        if kpt[2] == 0:
            continue
        if int(kpt[0]) == 0 and int(kpt[1]) == 0:
            continue
        cv2.circle(frame, (int(kpt[0]), int(kpt[1])),
                   radius=4, color=COLOR_JOINT, thickness=-1)
    return frame


def get_person_bbox(kpts_norm, width, height, padding=15):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    valid = kpts_px[kpts_px[:, 2] > 0]
    if len(valid) < 3:
        return None
    valid = valid[(valid[:, 0] > 1) & (valid[:, 1] > 1)]
    if len(valid) < 3:
        return None
    xs, ys = valid[:, 0], valid[:, 1]

    def iqr_clip(arr):
        q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
        iqr = q3 - q1
        return arr[(arr >= q1 - 1.5*iqr) & (arr <= q3 + 1.5*iqr)]

    xs_f, ys_f = iqr_clip(xs), iqr_clip(ys)
    if len(xs_f) == 0 or len(ys_f) == 0:
        return None
    x1 = max(0,         int(xs_f.min()) - padding)
    y1 = max(0,         int(ys_f.min()) - padding)
    x2 = min(width - 1, int(xs_f.max()) + padding)
    y2 = min(height- 1, int(ys_f.max()) + padding)
    if (x2-x1) < 20 or (y2-y1) < 20:
        return None
    return (x1, y1, x2, y2)


def draw_bbox(frame, bbox, label, confidence, class_id):
    if bbox is None:
        return frame
    x1, y1, x2, y2 = bbox
    color = COLOR_MAP.get(class_id, COLOR_NORMAL)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)

    tag_text = f"{label}  {confidence*100:.1f}%"
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
    (tw, tht), baseline = cv2.getTextSize(tag_text, font, fs, th)
    pad = 6
    tag_h = tht + baseline + pad * 2
    ty1 = y1 - tag_h if y1 >= tag_h else y1
    ty2 = ty1 + tag_h
    tx2 = min(x1 + tw + pad*2, frame.shape[1]-1)
    cv2.rectangle(frame, (x1, ty1), (tx2, ty2), color, -1)
    cv2.putText(frame, tag_text, (x1+pad, ty2-baseline-pad),
                font, fs, (255,255,255), th, lineType=cv2.LINE_AA)
    return frame


def process_video(video_path: Path, out_path: Path,
                  estimator, detector,
                  window_frames: int, step_frames: int, vote_windows: int):

    cap    = cv2.VideoCapture(str(video_path))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    history_frames = majority_vote_history_frames(window_frames, step_frames, vote_windows)
    kpt_buffer  = deque(maxlen=history_frames)
    cur_class   = 0
    cur_conf    = 1.0
    frame_idx   = 0
    t0          = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        kpts = estimator._infer_frame(frame, width, height)
        kpt_buffer.append(kpts)

        if frame_idx % step_frames == 0 and len(kpt_buffer) >= window_frames:
            buf  = np.stack(list(kpt_buffer), axis=0)
            result = detector.predict_majority_vote(
                buf,
                window_size=window_frames,
                step=step_frames,
                max_windows=vote_windows,
            )
            cur_class = int(result["predicted_class"])
            cur_conf  = float(result["confidence"])

        color = COLOR_MAP.get(cur_class, COLOR_NORMAL)
        label = LABEL_MAP.get(cur_class, "NORMAL")

        frame = draw_skeleton(frame, kpts, width, height, color)
        bbox  = get_person_bbox(kpts, width, height)
        frame = draw_bbox(frame, bbox, label, cur_conf, cur_class)

        if cur_class == 1:   # FALLING — viền đỏ
            cv2.rectangle(frame, (0, 0), (width-1, height-1), COLOR_FALLING, 6)

        elapsed = time.time() - t0
        fps_now = (frame_idx + 1) / max(elapsed, 1e-6)
        cv2.putText(frame, f"FPS: {fps_now:.1f}", (width-130, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.time() - t0
    return frame_idx, elapsed


def main(args):
    in_dir  = Path(args.indir)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(in_dir.glob("*.mp4")) + sorted(in_dir.glob("*.avi"))
    if not videos:
        print(f"⚠ Không tìm thấy video trong {in_dir}")
        return

    print(f"\n{'='*55}")
    print(f"  Batch Demo — {len(videos)} videos")
    print(f"  Input  : {in_dir}")
    print(f"  Output : {out_dir}")
    print(f"  Weights: {args.weights or 'random'}")
    print(f"{'='*55}\n")

    # Init models 1 lần dùng cho tất cả video
    print("Loading models...")
    estimator = PoseEstimator(PoseEstimatorConfig(
        model_size=DEFAULT_POSE_MODEL_SIZE, device="cuda",
        conf_threshold=0.5, kpt_conf_threshold=0.3,
        max_persons=1, target_fps=None,
    ))
    detector = FallDetector(
        weights_path=args.weights, device="cuda", threshold=0.5, max_frames=MAX_FRAMES
    )
    detector.model.eval()

    ok, fail = 0, 0

    for i, vp in enumerate(videos, 1):
        out_path = out_dir / (vp.stem + "_demo.mp4")
        print(f"[{i:3d}/{len(videos)}] {vp.name}")

        if out_path.exists():
            print(f"    ↩ Đã có, bỏ qua.")
            ok += 1
            continue

        try:
            frames, elapsed = process_video(
                vp, out_path, estimator, detector,
                window_frames=MAX_FRAMES, step_frames=args.step, vote_windows=args.vote_windows,
            )
            print(f"    ✓ {frames} frames  {elapsed:.1f}s  → {out_path.name}")
            ok += 1
        except Exception as e:
            print(f"    ✗ Lỗi: {e}")
            fail += 1

    print(f"\n{'─'*45}")
    print(f"  ✓ Done  : {ok}")
    print(f"  ✗ Failed: {fail}")
    print(f"  Output  : {out_dir}/")
    print(f"{'─'*45}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir",   type=str, required=True,
                        help="Folder chứa video input")
    parser.add_argument("--outdir",  type=str, default="demo_output",
                        help="Folder lưu video output")
    parser.add_argument("--weights", type=str, default=None,
                        help="Đường dẫn weights .pt")
    parser.add_argument("--step",    type=int, default=10,
                        help="Cập nhật prediction mỗi N frames (default 10)")
    parser.add_argument("--vote-windows", type=int, default=3,
                        help="Số window overlap gần nhất để majority vote (default 3)")
    args = parser.parse_args()
    main(args)
