"""
demo_video.py
-------------
Input  : video gốc
Output : video có skeleton + bounding box + label FALL/NORMAL overlay

Usage:
    python3 demo_video.py --video /path/to/video.mp4
    python3 demo_video.py --video /path/to/video.mp4 --weights model.pt
    python3 demo_video.py --video /path/to/video.mp4 --out result.mp4
    python3 demo_video.py --video /path/to/video.mp4 --gpu
    python3 demo_video.py --video /path/to/video.mp4 --device cuda
"""

import sys
import time
import argparse
import numpy as np
import cv2
import torch
from pathlib import Path
from collections import defaultdict, deque

# --- THÊM DÒNG NÀY ĐỂ IMPORT ALERT MANAGER ---
from alert_manager import AlertManager

sys.path.insert(0, str(Path(__file__).parent))

from pose import DEFAULT_TRACKER, PoseEstimator, PoseEstimatorConfig, SKELETON_PAIRS
from infer import FallDetector, majority_vote_history_frames

COLOR_NORMAL = (0, 200, 0)
COLOR_FALL   = (0, 0, 255)
COLOR_LYING  = (0, 200, 255)
COLOR_JOINT  = (255, 255, 0)
LABEL_MAP = {0: "NORMAL", 1: "FALLING", 2: "LYING"}


def draw_skeleton(frame, kpts_norm, width, height, color):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    for p1_idx, p2_idx in SKELETON_PAIRS:
        p1, p2 = kpts_px[p1_idx], kpts_px[p2_idx]
        # Bỏ qua nếu conf=0 HOẶC tọa độ pixel là (0,0)
        if p1[2] == 0 or p2[2] == 0:
            continue
        if (int(p1[0]) == 0 and int(p1[1]) == 0) or            (int(p2[0]) == 0 and int(p2[1]) == 0):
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
    """
    Tính bounding box bao quanh keypoints.
    Dùng IQR filtering để loại bỏ keypoints outlier bị detect sai vị trí.
    """
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height

    valid = kpts_px[kpts_px[:, 2] > 0]
    if len(valid) < 3:
        return None

    # Loại bỏ điểm tại (0,0) — keypoint bị missing nhưng conf vẫn > 0
    valid = valid[(valid[:, 0] > 1) & (valid[:, 1] > 1)]
    if len(valid) < 3:
        return None

    xs, ys = valid[:, 0], valid[:, 1]

    # IQR filter — loại điểm quá xa nhóm chính
    def iqr_clip(arr):
        q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return arr[(arr >= lo) & (arr <= hi)]

    xs_f = iqr_clip(xs)
    ys_f = iqr_clip(ys)

    if len(xs_f) == 0 or len(ys_f) == 0:
        return None

    x1 = max(0,          int(xs_f.min()) - padding)
    y1 = max(0,          int(ys_f.min()) - padding)
    x2 = min(width  - 1, int(xs_f.max()) + padding)
    y2 = min(height - 1, int(ys_f.max()) + padding)

    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return None

    return (x1, y1, x2, y2)


def draw_bbox(frame, bbox, label, confidence, class_id):
    """Vẽ bounding box + label tag. Tag hiện phía trên box, nếu không đủ chỗ thì hiện trong box."""
    if bbox is None:
        return frame

    x1, y1, x2, y2 = bbox
    color_map = {0: COLOR_NORMAL, 1: COLOR_FALL, 2: COLOR_LYING}
    color      = color_map.get(class_id, COLOR_NORMAL)
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness  = 2

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)

    # Label tag
    tag_text = f"{label}  {confidence*100:.1f}%"
    (tw, th), baseline = cv2.getTextSize(tag_text, font, font_scale, thickness)
    pad   = 6
    tag_h = th + baseline + pad * 2
    tag_w = tw + pad * 2

    # Vị trí tag: ưu tiên trên box, fallback vào trong box
    if y1 >= tag_h:
        ty1, ty2 = y1 - tag_h, y1
    else:
        ty1, ty2 = y1, y1 + tag_h

    tx1 = x1
    tx2 = min(x1 + tag_w, frame.shape[1] - 1)

    cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), color, -1)
    cv2.putText(frame, tag_text,
                (tx1 + pad, ty2 - baseline - pad),
                font, font_scale, (255, 255, 255), thickness,
                lineType=cv2.LINE_AA)

    return frame


def draw_fps(frame, fps):
    w = frame.shape[1]
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame


def color_for_track_id(tid: int):
    palette = [
        (0, 200, 0), (0, 0, 255), (0, 165, 255), (255, 0, 255), (255, 255, 0),
        (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 255),
    ]
    return palette[int(tid) % len(palette)]


def resolve_pose_model_path(pose_model: str = None) -> Path:
    candidates = []
    if pose_model:
        candidates.append(Path(pose_model).expanduser())

    candidates.extend([
        Path("/home/asilla/yolov8m-pose.pt"),
        Path(__file__).resolve().parent / "yolov8m-pose.pt",
        Path(__file__).resolve().parent / "yolov8m-pose.engine",
        Path("/home/asilla/yolov8n-pose.pt"),
        Path(__file__).resolve().parent / "yolov8n-pose.pt",
        Path(__file__).resolve().parent / "yolov8n-pose.engine",
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Không tìm thấy model pose cho demo. "
        f"Đã thử: {', '.join(str(p) for p in candidates)}"
    )


def infer_pose_model_size(pose_model_path: Path) -> str:
    name = pose_model_path.name.lower()
    for size in ("n", "s", "m", "l", "x"):
        if f"yolov8{size}-pose" in name:
            return size
    return "n"


def resolve_device(device: str = "auto") -> str:
    device = (device or "auto").lower()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Bạn đã chọn --device cuda nhưng CUDA không khả dụng trên máy này.")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Device không hợp lệ: {device}")


def run_demo(
    video_path,
    weights=None,
    out_path=None,
    step_frames=10,
    window_frames=30,
    vote_windows=3,
    pose_model=None,
    pose_imgsz=640,
    device="auto",
):
    print(f"\n{'='*55}")
    print(f"  Fall Detection Demo")
    print(f"{'='*55}")
    print(f"  Video   : {video_path}")
    print(f"  Weights : {weights or 'random (no weights)'}")
    print(f"{'='*55}\n")

    # ── Models ──
    print("Loading models...")
    device = resolve_device(device)
    pose_model_path = resolve_pose_model_path(pose_model)
    pose_model_size = infer_pose_model_size(pose_model_path)
    config = PoseEstimatorConfig(
        model_size=pose_model_size,
        model_path=str(pose_model_path),
        device=device,
        conf_threshold=0.5, kpt_conf_threshold=0.3,
        max_persons=5, target_fps=None,
        imgsz=int(pose_imgsz),
        enable_tracking=True,
        tracker=DEFAULT_TRACKER,
        persist_tracks=True,
        use_tensorrt=pose_model_path.suffix == ".engine",
    )
    estimator = PoseEstimator(config)
    detector  = FallDetector(weights_path=weights, device=device, threshold=0.5, max_frames=window_frames)
    print(f"  Pose model : {estimator.model_path}")
    print(f"  Pose device: {estimator.cfg.device}")
    print(f"  Tracker    : {estimator.cfg.tracker}")

    # --- THÊM DÒNG NÀY ĐỂ KHỞI TẠO BỘ CẢNH BÁO ---
    alert_managers = {}

    # ── Video I/O ──
    cap    = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    fps    = fps if fps and fps > 0 else 10.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if out_path is None:
        src = Path(video_path)
        out_path = str(src.parent / (src.stem + "_demo.mp4"))

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không thể tạo video output: {out_path}")

    print(f"  {width}x{height} @ {fps}fps — {total} frames")
    print(f"  Output : {out_path}\n")

    # ── State ──
    history_frames = majority_vote_history_frames(window_frames, step_frames, vote_windows)
    kpt_buffers = defaultdict(lambda: deque(maxlen=history_frames))
    class_by_id = defaultdict(int)
    conf_by_id = defaultdict(lambda: 0.5)
    last_kpts_by_id = {}
    last_bbox_by_id = {}
    pose_ticks = defaultdict(int)
    track_last_seen = {}
    cur_label   = "NORMAL"
    cur_conf    = 0.5
    cur_color  = COLOR_NORMAL
    frame_idx   = 0
    pose_cycle_idx = 0
    t_start     = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            pose_cycle_idx += 1
            tracks = estimator.infer_tracks(frame, width, height)

            for tr in tracks:
                tid = int(tr["id"])
                kpts = tr["kpts"]
                last_kpts_by_id[tid] = kpts
                last_bbox_by_id[tid] = tr.get("bbox")
                kpt_buffers[tid].append(kpts)
                pose_ticks[tid] += 1
                track_last_seen[tid] = pose_cycle_idx

                if tid not in alert_managers:
                    alert_managers[tid] = AlertManager()

                if pose_ticks[tid] % step_frames == 0 and len(kpt_buffers[tid]) >= window_frames:
                    result = detector.predict_majority_vote(
                        np.stack(list(kpt_buffers[tid]), axis=0),
                        window_size=window_frames,
                        step=step_frames,
                        max_windows=vote_windows,
                    )
                    pred = int(result["predicted_class"])
                    conf = float(result["confidence"])
                    class_by_id[tid] = pred
                    conf_by_id[tid] = conf
                    alert_managers[tid].update(class_id=pred, frame=frame.copy())

            stale_ids = [
                tid for tid, last_seen in list(track_last_seen.items())
                if pose_cycle_idx - last_seen > estimator.cfg.track_max_missing
            ]
            for tid in stale_ids:
                track_last_seen.pop(tid, None)
                kpt_buffers.pop(tid, None)
                last_kpts_by_id.pop(tid, None)
                last_bbox_by_id.pop(tid, None)
                pose_ticks.pop(tid, None)
                class_by_id.pop(tid, None)
                conf_by_id.pop(tid, None)
                alert_managers.pop(tid, None)

            if tracks:
                priority = {1: 2, 2: 1, 0: 0}
                best_tid = max(
                    (int(tr["id"]) for tr in tracks),
                    key=lambda tid: priority.get(int(class_by_id[tid]), 0),
                )
                best_class = int(class_by_id[best_tid])
                cur_label = LABEL_MAP.get(best_class, "NORMAL")
                cur_conf = float(conf_by_id[best_tid])
                cur_color = {0: COLOR_NORMAL, 1: COLOR_FALL, 2: COLOR_LYING}.get(best_class, COLOR_NORMAL)
            else:
                best_tid = None
                best_class = 0
                cur_label = "NORMAL"
                cur_conf = 0.5
                cur_color = COLOR_NORMAL

            for tr in tracks:
                tid = int(tr["id"])
                kpts = tr["kpts"]
                class_id = int(class_by_id[tid])
                conf = float(conf_by_id[tid])
                bbox = tr.get("bbox") or get_person_bbox(kpts, width, height, padding=20)
                track_color = color_for_track_id(tid)
                frame = draw_skeleton(frame, kpts, width, height, track_color)
                frame = draw_bbox(frame, bbox, f"ID {tid} {LABEL_MAP.get(class_id, 'NORMAL')}", conf, class_id)

            if best_tid is not None and best_class != 0:
                cv2.rectangle(frame, (0, 0), (width-1, height-1), cur_color, 6)

            # FPS
            elapsed = time.time() - t_start
            frame = draw_fps(frame, (frame_idx + 1) / max(elapsed, 1e-6))

            writer.write(frame)
            frame_idx += 1

            if frame_idx % 30 == 0:
                track_info = f"ID {best_tid}" if best_tid is not None else "no-track"
                print(f"  [{frame_idx:4d}/{total}]  {track_info}  {cur_label}  {cur_conf*100:.1f}%")
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t_start
    print(f"\n{'─'*45}")
    print(f"  Done! {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps)")
    print(f"  Saved : {out_path}")
    print(f"{'─'*45}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",   type=str, required=True)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--out",     type=str, default=None)
    parser.add_argument("--pose-model", type=str, default=None,
                        help="Path YOLO pose .pt/.engine. Mặc định sẽ ưu tiên yolov8m-pose nếu có.")
    parser.add_argument("--pose-imgsz", type=int, default=640,
                        help="Kích thước input cho YOLO pose (default 640)")
    parser.add_argument("--device",  type=str, choices=("auto", "cpu", "cuda"), default="auto",
                        help="Chọn device chạy inference: auto | cpu | cuda (default: auto)")
    parser.add_argument("--gpu", action="store_true",
                        help="Alias của --device cuda")
    parser.add_argument("--step",    type=int, default=15,
                        help="Cập nhật prediction mỗi N frames (default 15)")
    parser.add_argument("--vote-windows", type=int, default=3,
                        help="Số window overlap gần nhất để majority vote (default 3)")
    args = parser.parse_args()

    device = "cuda" if args.gpu else args.device

    run_demo(
        video_path=args.video,
        weights=args.weights,
        out_path=args.out,
        pose_model=args.pose_model,
        pose_imgsz=args.pose_imgsz,
        step_frames=args.step,
        vote_windows=args.vote_windows,
        device=device,
    )
