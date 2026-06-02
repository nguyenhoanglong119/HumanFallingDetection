"""
evaluate_videos.py
------------------
Đánh giá bộ video theo cấu trúc:

    eval/
      normal/
      falling/
      lying/

Output:
    - Confusion matrix 3x3 toàn bộ
    - Confusion matrix one-vs-rest cho từng class
    - Precision / Recall / F1 theo class
    - CSV kết quả từng video
    - JSON report tổng hợp

Usage:
    python3 evaluate_videos.py --eval-dir /home/asilla/eval --weights checkpoints/.../best.pt
    python3 evaluate_videos.py --eval-dir /home/asilla/eval --mode sliding --step 10
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import CLASS_TO_IDX, LABEL_MAP


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
CLASS_NAMES = [LABEL_MAP[idx] for idx in sorted(LABEL_MAP)]
DEFAULT_TRACKER = "bytetrack.yaml"
MAX_FRAMES = 30


def resolve_device(device: str = "auto") -> str:
    import torch

    device = (device or "auto").lower().strip()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Bạn chọn --device cuda nhưng CUDA không khả dụng trên máy này.")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Device không hợp lệ: {device}")


def resolve_pose_model_path(pose_model: str = None) -> Path:
    candidates: List[Path] = []
    if pose_model:
        candidates.append(Path(pose_model).expanduser())

    base_dir = Path(__file__).resolve().parent
    candidates.extend([
        Path("/home/asilla/yolov8n-pose.pt"),
        base_dir / "yolov8n-pose.pt",
        base_dir / "yolov8n-pose.engine",
        Path("/home/asilla/yolov8m-pose.pt"),
        base_dir / "yolov8m-pose.pt",
        base_dir / "yolov8m-pose.engine",
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Không tìm thấy pose model. "
        f"Đã thử: {', '.join(str(path) for path in candidates)}"
    )


def infer_pose_model_size(pose_model_path: Path) -> str:
    name = pose_model_path.name.lower()
    for size in ("n", "s", "m", "l", "x"):
        if f"yolov8{size}-pose" in name:
            return size
    return "n"


def resolve_weights_path(weights: str = None) -> Path:
    try:
        import tensorrt as trt  # type: ignore
    except Exception:
        trt = None

    if weights:
        weights_path = Path(weights).expanduser()
        if not weights_path.exists():
            raise FileNotFoundError(f"Không tìm thấy weights: {weights_path}")
        if weights_path.suffix == ".engine" and trt is None:
            raise RuntimeError(
                f"TensorRT không khả dụng nhưng bạn đang chọn engine: {weights_path}"
            )
        return weights_path

    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "checkpoints" / "le2i_v1_2_newstgcn" / "best.pt",
        base_dir / "checkpoints" / "le2i_v1_2_newstgcn" / "best.engine",
        base_dir / "checkpoints" / "le2i_v1_2" / "best.pt",
    ]
    candidates.extend(sorted((base_dir / "checkpoints").glob("*/best.pt")))
    if trt is not None:
        candidates.extend(sorted((base_dir / "checkpoints").glob("*/best.engine")))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Không tìm thấy weights ST-GCN. Hãy truyền --weights rõ ràng."
    )


def find_videos(class_dir: Path) -> List[Path]:
    def natural_key(path: Path):
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)
        ]

    return sorted(
        [path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS],
        key=natural_key,
    )


def parse_label_weights(weights_text: Optional[str]) -> Dict[str, float]:
    weights = {label: 0.0 for label in CLASS_NAMES}
    if not weights_text:
        return weights

    for chunk in weights_text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                "Sai định dạng trọng số. Ví dụ hợp lệ: normal=0.2,falling=0.5,lying=0.3"
            )
        label, raw_value = chunk.split("=", 1)
        label = label.strip().lower()
        if label not in weights:
            raise ValueError(f"Class không hợp lệ trong trọng số: {label}")
        weights[label] = float(raw_value.strip())

    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Tổng trọng số phải lớn hơn 0.")
    return weights


def aggregate_window_predictions(results: List[dict]) -> dict:
    vote_counts = Counter(result["predicted_class"] for result in results)
    mean_probs: Dict[int, float] = {}

    for class_idx in LABEL_MAP:
        class_name = LABEL_MAP[class_idx].upper()
        mean_probs[class_idx] = float(np.mean([
            result["probabilities"].get(class_name, 0.0) for result in results
        ]))

    predicted_class = max(
        vote_counts,
        key=lambda class_idx: (vote_counts[class_idx], mean_probs[class_idx]),
    )
    confidence = mean_probs[predicted_class]

    return {
        "predicted_class": int(predicted_class),
        "label": LABEL_MAP[int(predicted_class)].upper(),
        "confidence": confidence,
        "probabilities": {
            LABEL_MAP[class_idx].upper(): mean_probs[class_idx]
            for class_idx in sorted(LABEL_MAP)
        },
        "num_windows": len(results),
        "votes": {LABEL_MAP[idx]: int(vote_counts.get(idx, 0)) for idx in sorted(LABEL_MAP)},
    }


def predict_video(
    video_path: Path,
    estimator,
    detector,
    mode: str = "sliding",
    step: int = 10,
    window_frames: int = MAX_FRAMES,
    min_window_frames: int = 10,
) -> Tuple[dict, np.ndarray]:
    reset_estimator_tracking_state(estimator)

    keypoints = estimator.process_video(str(video_path))
    num_frames = int(keypoints.shape[0])

    if mode == "clip" or num_frames < min_window_frames or num_frames < window_frames:
        result = detector.predict_from_keypoints(keypoints)
        result["num_windows"] = 1
        result["votes"] = {LABEL_MAP[idx]: int(idx == result["predicted_class"]) for idx in sorted(LABEL_MAP)}
        return result, keypoints

    window_results = detector.predict_sliding_window(
        keypoints,
        window_size=window_frames,
        step=step,
    )

    if not window_results:
        result = detector.predict_from_keypoints(keypoints)
        result["num_windows"] = 1
        result["votes"] = {LABEL_MAP[idx]: int(idx == result["predicted_class"]) for idx in sorted(LABEL_MAP)}
        return result, keypoints

    return aggregate_window_predictions(window_results), keypoints


def reset_estimator_tracking_state(estimator) -> None:
    estimator._primary_track_id = None
    estimator._track_frame_index = 0
    estimator._next_track_id = 1
    estimator._track_memory = {}
    estimator._raw_to_local_track_id = {}


def build_confusion_matrix(y_true: List[int], y_pred: List[int], num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_idx, pred_idx in zip(y_true, y_pred):
        cm[int(true_idx), int(pred_idx)] += 1
    return cm


def compute_binary_confusion(y_true: List[int], y_pred: List[int], class_idx: int) -> Dict[str, int]:
    tp = fp = fn = tn = 0
    for true_value, pred_value in zip(y_true, y_pred):
        true_positive = int(true_value == class_idx)
        pred_positive = int(pred_value == class_idx)
        if true_positive and pred_positive:
            tp += 1
        elif not true_positive and pred_positive:
            fp += 1
        elif true_positive and not pred_positive:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_weighted_evaluation(
    y_true: List[int],
    y_pred: List[int],
    class_weights: Dict[str, float],
) -> Dict[str, object]:
    weighted_total = 0.0
    weighted_correct = 0.0
    per_class: Dict[str, dict] = {}

    for class_name in CLASS_NAMES:
        per_class[class_name] = {
            "weight": float(class_weights.get(class_name, 0.0)),
            "total_videos": 0,
            "correct_videos": 0,
            "weighted_total": 0.0,
            "weighted_correct": 0.0,
            "class_accuracy": 0.0,
        }

    for true_idx, pred_idx in zip(y_true, y_pred):
        true_label = LABEL_MAP[int(true_idx)]
        weight = float(class_weights.get(true_label, 0.0))
        weighted_total += weight
        per_class[true_label]["total_videos"] += 1
        per_class[true_label]["weighted_total"] += weight

        if int(true_idx) == int(pred_idx):
            weighted_correct += weight
            per_class[true_label]["correct_videos"] += 1
            per_class[true_label]["weighted_correct"] += weight

    for class_name in CLASS_NAMES:
        total_videos = per_class[class_name]["total_videos"]
        per_class[class_name]["class_accuracy"] = safe_divide(
            per_class[class_name]["correct_videos"],
            total_videos,
        )

    return {
        "weights": {label: float(class_weights.get(label, 0.0)) for label in CLASS_NAMES},
        "weighted_correct": weighted_correct,
        "weighted_total": weighted_total,
        "weighted_accuracy": safe_divide(weighted_correct, weighted_total),
        "per_class": per_class,
    }


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def compute_metrics(cm: np.ndarray) -> Dict[str, dict]:
    metrics: Dict[str, dict] = {}
    total = int(cm.sum())
    correct = int(np.trace(cm))

    for class_idx, class_name in enumerate(CLASS_NAMES):
        tp = int(cm[class_idx, class_idx])
        fp = int(cm[:, class_idx].sum() - tp)
        fn = int(cm[class_idx, :].sum() - tp)
        support = int(cm[class_idx, :].sum())
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        metrics[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    metrics["overall"] = {
        "accuracy": safe_divide(correct, total),
        "total_samples": total,
    }
    return metrics


def format_matrix(cm: np.ndarray, labels: List[str]) -> str:
    row_header = "true\\pred"
    col_width = max(len(row_header), max(len(label) for label in labels), 7) + 2
    lines = []
    header = row_header.ljust(col_width) + "".join(label.rjust(col_width) for label in labels)
    lines.append(header)
    for idx, label in enumerate(labels):
        row_values = "".join(str(int(value)).rjust(col_width) for value in cm[idx])
        lines.append(label.ljust(col_width) + row_values)
    return "\n".join(lines)


def format_binary_matrix(class_name: str, stats: Dict[str, int]) -> str:
    lines = [
        f"[{class_name}] one-vs-rest",
        "true\\pred    positive  negative",
        f"positive      {stats['tp']:>8}  {stats['fn']:>8}",
        f"negative      {stats['fp']:>8}  {stats['tn']:>8}",
    ]
    return "\n".join(lines)


def save_predictions_csv(rows: List[dict], output_path: Path) -> None:
    fieldnames = [
        "video",
        "true_label",
        "pred_label",
        "confidence",
        "num_frames",
        "num_windows",
        "prob_normal",
        "prob_falling",
        "prob_lying",
        "vote_normal",
        "vote_falling",
        "vote_lying",
        "status",
        "error",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix_csv(cm: np.ndarray, output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/pred", *CLASS_NAMES])
        for idx, class_name in enumerate(CLASS_NAMES):
            writer.writerow([class_name, *cm[idx].tolist()])


def collect_misclassified(rows: List[dict]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        true_label = row.get("true_label", "")
        pred_label = row.get("pred_label", "")
        if not true_label or not pred_label or true_label == pred_label:
            continue
        key = f"{true_label}->{pred_label}"
        grouped.setdefault(key, []).append({
            "video": row.get("video", ""),
            "confidence": row.get("confidence", ""),
            "num_frames": row.get("num_frames", ""),
            "num_windows": row.get("num_windows", ""),
            "prob_normal": row.get("prob_normal", ""),
            "prob_falling": row.get("prob_falling", ""),
            "prob_lying": row.get("prob_lying", ""),
            "vote_normal": row.get("vote_normal", ""),
            "vote_falling": row.get("vote_falling", ""),
            "vote_lying": row.get("vote_lying", ""),
        })
    return grouped


def save_misclassified_csv(grouped: Dict[str, List[dict]], output_path: Path) -> None:
    fieldnames = [
        "true_label",
        "pred_label",
        "video",
        "confidence",
        "num_frames",
        "num_windows",
        "prob_normal",
        "prob_falling",
        "prob_lying",
        "vote_normal",
        "vote_falling",
        "vote_lying",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key, items in sorted(grouped.items()):
            true_label, pred_label = key.split("->", 1)
            for item in items:
                writer.writerow({
                    "true_label": true_label,
                    "pred_label": pred_label,
                    **item,
                })


def draw_summary_banner(frame, true_label: str, pred_label: str) -> np.ndarray:
    true_text = f"TRUE: {true_label.upper()}"
    pred_text = f"VIDEO_PRED: {pred_label.upper()}"
    cv2.rectangle(frame, (12, 12), (520, 80), (20, 20, 20), -1)
    cv2.putText(frame, true_text, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    pred_color = {
        "normal": (0, 200, 0),
        "falling": (0, 0, 255),
        "lying": (0, 200, 255),
    }.get(pred_label.lower(), (255, 255, 255))
    cv2.putText(frame, pred_text, (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.8, pred_color, 2, lineType=cv2.LINE_AA)
    return frame


def render_misclassified_video(
    video_path: Path,
    output_path: Path,
    estimator,
    detector,
    true_label: str,
    pred_label: str,
    step_frames: int,
    window_frames: int,
    draw_skeleton_fn,
    draw_bbox_fn,
    get_person_bbox_fn,
    draw_fps_fn,
    color_for_track_id_fn,
    label_map_display: Dict[int, str],
) -> None:
    reset_estimator_tracking_state(estimator)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video để render misclass: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không thể tạo video output: {output_path}")

    color_normal = (0, 200, 0)
    color_fall = (0, 0, 255)
    color_lying = (0, 200, 255)

    kpt_buffers = defaultdict(lambda: deque(maxlen=window_frames))
    class_by_id = defaultdict(int)
    conf_by_id = defaultdict(lambda: 0.5)
    last_kpts_by_id = {}
    last_bbox_by_id = {}
    pose_ticks = defaultdict(int)
    track_last_seen = {}
    pose_cycle_idx = 0
    frame_idx = 0
    t_start = time.time()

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

                if pose_ticks[tid] % step_frames == 0 and len(kpt_buffers[tid]) >= window_frames:
                    result = detector.predict_from_keypoints(np.stack(list(kpt_buffers[tid]), axis=0))
                    class_by_id[tid] = int(result["predicted_class"])
                    conf_by_id[tid] = float(result["confidence"])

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

            if tracks:
                priority = {1: 2, 2: 1, 0: 0}
                best_tid = max(
                    (int(tr["id"]) for tr in tracks),
                    key=lambda tid: priority.get(int(class_by_id[tid]), 0),
                )
                best_class = int(class_by_id[best_tid])
                best_color = {0: color_normal, 1: color_fall, 2: color_lying}.get(best_class, color_normal)
            else:
                best_tid = None
                best_class = 0
                best_color = color_normal

            for tid, kpts in list(last_kpts_by_id.items()):
                class_id = int(class_by_id[tid])
                conf = float(conf_by_id[tid])
                bbox = last_bbox_by_id.get(tid) or get_person_bbox_fn(kpts, width, height, padding=20)
                track_color = color_for_track_id_fn(tid)
                frame = draw_skeleton_fn(frame, kpts, width, height, track_color)
                frame = draw_bbox_fn(frame, bbox, f"ID {tid} {label_map_display.get(class_id, 'NORMAL')}", conf, class_id)

            if best_tid is not None and best_class != 0:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), best_color, 6)

            frame = draw_summary_banner(frame, true_label=true_label, pred_label=pred_label)
            elapsed = time.time() - t_start
            frame = draw_fps_fn(frame, (frame_idx + 1) / max(elapsed, 1e-6))

            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()


def export_misclassified_videos(
    grouped: Dict[str, List[dict]],
    output_dir: Path,
    estimator,
    detector,
    step_frames: int,
    window_frames: int,
) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported_paths: List[str] = []

    from demo_video import (
        LABEL_MAP as LABEL_MAP_DISPLAY,
        color_for_track_id,
        draw_bbox,
        draw_fps,
        draw_skeleton,
        get_person_bbox,
    )

    for key, items in sorted(grouped.items()):
        true_label, pred_label = key.split("->", 1)
        pair_dir = output_dir / f"true_{true_label}__pred_{pred_label}"
        pair_dir.mkdir(parents=True, exist_ok=True)

        for index, item in enumerate(items, start=1):
            src_path = Path(item["video"])
            if not src_path.exists():
                continue

            dst_name = (
                f"{index:02d}__true_{true_label}__pred_{pred_label}__{src_path.stem}_misclass.mp4"
            )
            dst_path = pair_dir / dst_name
            render_misclassified_video(
                video_path=src_path,
                output_path=dst_path,
                estimator=estimator,
                detector=detector,
                true_label=true_label,
                pred_label=pred_label,
                step_frames=step_frames,
                window_frames=window_frames,
                draw_skeleton_fn=draw_skeleton,
                draw_bbox_fn=draw_bbox,
                get_person_bbox_fn=get_person_bbox,
                draw_fps_fn=draw_fps,
                color_for_track_id_fn=color_for_track_id,
                label_map_display=LABEL_MAP_DISPLAY,
            )
            exported_paths.append(str(dst_path))

    return exported_paths


def print_misclassified(grouped: Dict[str, List[dict]]) -> None:
    if not grouped:
        print("Không có video bị báo sai.")
        return

    for key, items in sorted(grouped.items()):
        print(f"{key} ({len(items)} videos)")
        for item in items:
            video_name = Path(item["video"]).name
            print(
                f"  - {video_name} | conf={item['confidence']} | "
                f"votes(n/f/l)=({item['vote_normal']}/{item['vote_falling']}/{item['vote_lying']})"
            )
        print("")


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá bộ video fall detection bằng confusion matrix.")
    parser.add_argument("--eval-dir", type=str, default="/home/asilla/eval", help="Thư mục eval chứa normal/falling/lying")
    parser.add_argument("--weights", type=str, default=None, help="Weights .pt/.engine cho ST-GCN")
    parser.add_argument("--pose-model", type=str, default=None, help="Pose model .pt/.engine (optional)")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--mode", type=str, default="sliding", choices=["sliding", "clip"], help="Cách gom dự đoán theo video")
    parser.add_argument("--eval-class-weights", type=str, default="normal=0.2,falling=0.5,lying=0.3", help="Trọng số dùng riêng cho phần đánh giá. Mặc định: normal=0.2,falling=0.5,lying=0.3")
    parser.add_argument("--step", type=int, default=10, help="Sliding step theo frame")
    parser.add_argument("--window-frames", type=int, default=MAX_FRAMES, help="Số frame mỗi window ST-GCN")
    parser.add_argument("--min-window-frames", type=int, default=10, help="Ít hơn ngưỡng này thì fallback sang clip mode")
    parser.add_argument("--target-fps", type=int, default=10, help="FPS mục tiêu khi extract pose")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu report")
    return parser.parse_args()


def main():
    args = parse_args()
    eval_dir = Path(args.eval_dir).expanduser()
    if not eval_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy eval dir: {eval_dir}")

    try:
        from infer import FallDetector
        from pose import PoseEstimator, PoseEstimatorConfig
    except ModuleNotFoundError as exc:
        missing_module = exc.name or "dependency"
        raise RuntimeError(
            f"Thiếu module '{missing_module}'. Hãy chạy script trong đúng Python environment của project."
        ) from exc

    device = resolve_device(args.device)
    eval_class_weights = parse_label_weights(args.eval_class_weights)
    weights_path = resolve_weights_path(args.weights)
    pose_model_path = resolve_pose_model_path(args.pose_model)
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else Path(__file__).resolve().parent / "eval_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_config = PoseEstimatorConfig(
        model_size=infer_pose_model_size(pose_model_path),
        model_path=str(pose_model_path),
        device=device,
        conf_threshold=0.5,
        kpt_conf_threshold=0.3,
        max_persons=1,
        target_fps=args.target_fps,
        imgsz=416,
        enable_tracking=True,
        tracker=DEFAULT_TRACKER,
        persist_tracks=True,
        use_tensorrt=pose_model_path.suffix == ".engine",
    )

    print(f"\n{'=' * 60}")
    print("Video Evaluation")
    print(f"{'=' * 60}")
    print(f"Eval dir    : {eval_dir}")
    print(f"Weights     : {weights_path}")
    print(f"Pose model  : {pose_model_path}")
    print(f"Device      : {device}")
    print(f"Mode        : {args.mode}")
    print(f"Eval weight : {eval_class_weights}")
    print(f"Step        : {args.step}")
    print(f"Window      : {args.window_frames}")
    print(f"Target FPS  : {args.target_fps}")
    print(f"Output dir  : {output_dir}")
    print(f"{'=' * 60}\n")

    estimator = PoseEstimator(pose_config)
    detector = FallDetector(weights_path=str(weights_path), device=device, threshold=0.5, max_frames=args.window_frames)

    rows: List[dict] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    processed_count = 0
    failed_count = 0
    t0 = time.time()

    for class_name in CLASS_NAMES:
        class_dir = eval_dir / class_name
        if not class_dir.exists():
            print(f"[WARN] Bỏ qua class '{class_name}' vì không có thư mục: {class_dir}")
            continue

        videos = find_videos(class_dir)
        print(f"[{class_name}] {len(videos)} videos")

        for video_path in videos:
            true_idx = CLASS_TO_IDX[class_name]
            print(f"  - {video_path.name}")
            try:
                result, keypoints = predict_video(
                    video_path=video_path,
                    estimator=estimator,
                    detector=detector,
                    mode=args.mode,
                    step=args.step,
                    window_frames=args.window_frames,
                    min_window_frames=args.min_window_frames,
                )
                pred_idx = int(result["predicted_class"])
                y_true.append(true_idx)
                y_pred.append(pred_idx)
                processed_count += 1

                print(
                    f"    true={class_name:<7} pred={LABEL_MAP[pred_idx]:<7} "
                    f"conf={result['confidence']:.4f} frames={keypoints.shape[0]} windows={result.get('num_windows', 1)}"
                )

                rows.append({
                    "video": str(video_path),
                    "true_label": class_name,
                    "pred_label": LABEL_MAP[pred_idx],
                    "confidence": f"{result['confidence']:.6f}",
                    "num_frames": int(keypoints.shape[0]),
                    "num_windows": int(result.get("num_windows", 1)),
                    "prob_normal": f"{result['probabilities'].get('NORMAL', 0.0):.6f}",
                    "prob_falling": f"{result['probabilities'].get('FALLING', 0.0):.6f}",
                    "prob_lying": f"{result['probabilities'].get('LYING', 0.0):.6f}",
                    "vote_normal": int(result.get("votes", {}).get("normal", 0)),
                    "vote_falling": int(result.get("votes", {}).get("falling", 0)),
                    "vote_lying": int(result.get("votes", {}).get("lying", 0)),
                    "status": "ok",
                    "error": "",
                })
            except Exception as exc:
                failed_count += 1
                print(f"    ERROR: {exc}")
                rows.append({
                    "video": str(video_path),
                    "true_label": class_name,
                    "pred_label": "",
                    "confidence": "",
                    "num_frames": "",
                    "num_windows": "",
                    "prob_normal": "",
                    "prob_falling": "",
                    "prob_lying": "",
                    "vote_normal": "",
                    "vote_falling": "",
                    "vote_lying": "",
                    "status": "error",
                    "error": str(exc),
                })

    if not y_true:
        raise RuntimeError("Không có video nào được đánh giá thành công.")

    elapsed = time.time() - t0
    cm = build_confusion_matrix(y_true, y_pred, num_classes=len(CLASS_NAMES))
    metrics = compute_metrics(cm)
    weighted_evaluation = compute_weighted_evaluation(y_true, y_pred, eval_class_weights)
    per_class_binary = {
        class_name: compute_binary_confusion(y_true, y_pred, CLASS_TO_IDX[class_name])
        for class_name in CLASS_NAMES
    }
    misclassified = collect_misclassified(rows)

    predictions_csv = output_dir / "predictions.csv"
    confusion_csv = output_dir / "confusion_matrix.csv"
    misclassified_csv = output_dir / "misclassified_videos.csv"
    misclass_dir = output_dir / "misclass"
    report_json = output_dir / "report.json"

    save_predictions_csv(rows, predictions_csv)
    save_confusion_matrix_csv(cm, confusion_csv)
    save_misclassified_csv(misclassified, misclassified_csv)
    exported_misclassified_paths = export_misclassified_videos(
        misclassified,
        misclass_dir,
        estimator=estimator,
        detector=detector,
        step_frames=args.step,
        window_frames=args.window_frames,
    )

    report = {
        "eval_dir": str(eval_dir),
        "weights": str(weights_path),
        "pose_model": str(pose_model_path),
        "device": device,
        "mode": args.mode,
        "step": args.step,
        "window_frames": args.window_frames,
        "target_fps": args.target_fps,
        "processed_videos": processed_count,
        "failed_videos": failed_count,
        "elapsed_sec": elapsed,
        "labels": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "metrics": metrics,
        "weighted_evaluation": weighted_evaluation,
        "binary_confusion_per_class": per_class_binary,
        "misclassified_videos": misclassified,
        "misclassified_video_exports": exported_misclassified_paths,
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print("Confusion Matrix 3x3")
    print(f"{'=' * 60}")
    print(format_matrix(cm, CLASS_NAMES))

    print(f"\n{'=' * 60}")
    print("Per-Class Binary Confusion")
    print(f"{'=' * 60}")
    for class_name in CLASS_NAMES:
        print(format_binary_matrix(class_name, per_class_binary[class_name]))
        class_metrics = metrics[class_name]
        print(
            f"precision={class_metrics['precision']:.4f} "
            f"recall={class_metrics['recall']:.4f} "
            f"f1={class_metrics['f1']:.4f} "
            f"support={class_metrics['support']}"
        )
        print("")

    print(f"{'=' * 60}")
    print("Weighted Evaluation")
    print(f"{'=' * 60}")
    print(f"weights   : {weighted_evaluation['weights']}")
    print(f"w-accuracy: {weighted_evaluation['weighted_accuracy']:.4f}")
    for class_name in CLASS_NAMES:
        class_info = weighted_evaluation["per_class"][class_name]
        print(
            f"{class_name:<8} weight={class_info['weight']:.3f} "
            f"acc={class_info['class_accuracy']:.4f} "
            f"correct={class_info['correct_videos']}/{class_info['total_videos']}"
        )
    print("")

    print(f"{'=' * 60}")
    print("Misclassified Videos")
    print(f"{'=' * 60}")
    print_misclassified(misclassified)
    print(f"Misclass dir: {misclass_dir}\n")

    print(f"{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    print(f"Processed : {processed_count}")
    print(f"Failed    : {failed_count}")
    print(f"Accuracy  : {metrics['overall']['accuracy']:.4f}")
    print(f"Elapsed   : {elapsed:.1f}s")
    print(f"CSV       : {predictions_csv}")
    print(f"Matrix    : {confusion_csv}")
    print(f"Wrong CSV  : {misclassified_csv}")
    print(f"Misclass   : {misclass_dir}")
    print(f"Report    : {report_json}")


if __name__ == "__main__":
    main()
