"""
Pose Estimation Module - Fall Detection Pipeline
=================================================
Stage 1: Video Input -> Pose Estimation -> Keypoints [T, V, C]

Model   : YOLOv8-Pose
Joints  : 17 keypoints (COCO format)
Output  : numpy array [T, V, C]
            T = number of frames
            V = 17 (joints)
            C = 3  (x, y, confidence)

COCO Keypoint Order:
    0: nose         1: left_eye      2: right_eye
    3: left_ear     4: right_ear     5: left_shoulder
    6: right_shoulder               7: left_elbow
    8: right_elbow  9: left_wrist   10: right_wrist
   11: left_hip    12: right_hip    13: left_knee
   14: right_knee  15: left_ankle   16: right_ankle

Usage:
    estimator = PoseEstimator(PoseEstimatorConfig(model_size='n', device='cuda'))
    keypoints = estimator.process_video("input.mp4")
    # keypoints.shape -> (T, 17, 3)
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

NUM_JOINTS = 17  # COCO keypoints

COCO_JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

SKELETON_PAIRS = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

YOLO_MODELS = {
    "n": "yolov8n-pose.pt",
    "s": "yolov8s-pose.pt",
    "m": "yolov8m-pose.pt",
    "l": "yolov8l-pose.pt",
    "x": "yolov8x-pose.pt",
}

DEFAULT_POSE_MODEL_SIZE = "n"
DEFAULT_TRACKER = "bytetrack.yaml"
DEFAULT_FALLBACK_MODEL_SIZES = ("m", "s", "l", "x")


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

@dataclass
class PoseEstimatorConfig:
    model_size: str = DEFAULT_POSE_MODEL_SIZE
    model_path: Optional[str] = None
    device: str = "cuda"
    conf_threshold: float = 0.5
    kpt_conf_threshold: float = 0.3
    max_persons: int = 5   # giới hạn mềm, chỉ dùng nếu cần
    target_fps: Optional[int] = None
    imgsz: int = 640
    use_tensorrt: bool = True
    enable_tracking: bool = False
    use_model_tracker: bool = True
    tracker: str = DEFAULT_TRACKER
    persist_tracks: bool = True
    fallback_model_sizes: Tuple[str, ...] = DEFAULT_FALLBACK_MODEL_SIZES
    min_visible_joints: int = 4
    track_max_missing: int = 12
    track_iou_threshold: float = 0.2
    track_center_threshold: float = 0.12
    track_reid_max_missing: int = 90
    track_reid_feature_threshold: float = 0.35
    track_reid_center_threshold: float = 0.28
    track_reid_scale_threshold: float = 0.8
    track_reid_min_overlap_joints: int = 5
    prefer_source_track_ids: bool = True


# ──────────────────────────────────────────────
# Main Class
# ──────────────────────────────────────────────

class PoseEstimator:
    """
    Extract keypoint sequences from video using YOLOv8-Pose.

    Returns keypoints as numpy array [T, V, C]:
        T: số frames
        V: 17 joints (COCO)
        C: 3 channels -> (x_normalized, y_normalized, confidence)
    """

    def __init__(self, config: Optional[PoseEstimatorConfig] = None):
        self.cfg = config or PoseEstimatorConfig()
        self._setup_device()
        self._load_model()
        self.reset_tracking_state()

    def reset_tracking_state(self):
        self._primary_track_id: Optional[int] = None
        self._track_frame_index = 0
        self._next_track_id = 1
        self._track_memory: Dict[int, Dict[str, Any]] = {}
        self._raw_to_local_track_id: Dict[int, int] = {}

    @staticmethod
    def _clone_tracking_value(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, dict):
            return {
                key: PoseEstimator._clone_tracking_value(sub_value)
                for key, sub_value in value.items()
            }
        if isinstance(value, list):
            return [PoseEstimator._clone_tracking_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(PoseEstimator._clone_tracking_value(item) for item in value)
        return value

    def get_tracking_state(self) -> Dict[str, Any]:
        return {
            "primary_track_id": self._primary_track_id,
            "track_frame_index": self._track_frame_index,
            "next_track_id": self._next_track_id,
            "track_memory": self._clone_tracking_value(self._track_memory),
            "raw_to_local_track_id": dict(self._raw_to_local_track_id),
        }

    def set_tracking_state(self, state: Optional[Dict[str, Any]]):
        if not state:
            self.reset_tracking_state()
            return

        self._primary_track_id = state.get("primary_track_id")
        self._track_frame_index = int(state.get("track_frame_index", 0))
        self._next_track_id = int(state.get("next_track_id", 1))
        self._track_memory = self._clone_tracking_value(state.get("track_memory", {}))
        self._raw_to_local_track_id = {
            int(source_id): int(local_id)
            for source_id, local_id in dict(state.get("raw_to_local_track_id", {})).items()
        }

    def _setup_device(self):
        if self.cfg.device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA không khả dụng, chuyển sang CPU.")
                self.cfg.device = "cpu"
            else:
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"Sử dụng GPU: {gpu_name}")
        else:
            logger.info("Sử dụng CPU.")

    def _load_model(self):
        use_tensorrt = getattr(self.cfg, 'use_tensorrt', False)
        candidate_dirs = [BASE_DIR, PROJECT_DIR]
        requested_size = str(self.cfg.model_size or DEFAULT_POSE_MODEL_SIZE).lower().strip()

        candidates = []
        searched_files = []
        explicit_model_path = getattr(self.cfg, "model_path", None)
        if explicit_model_path:
            explicit_candidate = Path(explicit_model_path).expanduser()
            searched_files.append(str(explicit_candidate))
            if explicit_candidate.exists():
                candidates.append((requested_size, explicit_candidate, explicit_candidate.suffix == ".engine"))
        for size in self._model_size_priority():
            model_name = YOLO_MODELS[size]
            for d in candidate_dirs:
                engine_path = d / model_name.replace(".pt", ".engine")
                pt_path = d / model_name
                searched_files.extend([str(engine_path), str(pt_path)])
                if use_tensorrt and engine_path.exists():
                    candidates.append((size, engine_path, True))
                if pt_path.exists():
                    candidates.append((size, pt_path, False))

        if not candidates:
            raise FileNotFoundError(
                "Không tìm thấy YOLO pose model cục bộ. "
                f"Đã tìm các file: {', '.join(searched_files)}"
            )

        errors = []
        for size, candidate, is_engine in candidates:
            try:
                self.model = YOLO(str(candidate), task='pose')
                if not is_engine:
                    self.model.to(self.cfg.device)
                if size != requested_size:
                    logger.warning(
                        "Không tìm thấy model YOLOv8-Pose size='%s', fallback sang size='%s' (%s).",
                        requested_size,
                        size,
                        candidate.name,
                    )
                self.cfg.model_size = size
                self.cfg.use_tensorrt = is_engine
                self.model_path = candidate
                return
            except Exception as e:
                errors.append(f"{candidate.name}: {e}")

        raise RuntimeError("Không thể load YOLO pose model. " + " | ".join(errors))

    def _model_size_priority(self) -> List[str]:
        priority: List[str] = []

        def add(size: str):
            size = str(size).lower().strip()
            if size in YOLO_MODELS and size not in priority:
                priority.append(size)

        add(self.cfg.model_size or DEFAULT_POSE_MODEL_SIZE)
        for size in getattr(self.cfg, "fallback_model_sizes", DEFAULT_FALLBACK_MODEL_SIZES):
            add(size)
        for size in YOLO_MODELS:
            add(size)
        return priority
    
    # ── Core Processing ──────────────────────

    def infer_tracks(self, frame: np.ndarray, width: int, height: int) -> List[Dict[str, Any]]:
        """
        Multi-person inference with optional tracking.

        Returns:
            list of tracks, each dict:
              - id: int (track id nếu có, nếu không có sẽ là index)
              - kpts: np.ndarray [17,3] normalized
              - bbox: tuple(x1,y1,x2,y2) pixel int or None
              - conf: float (bbox confidence, nếu có)
        """
        self._track_frame_index += 1
        use_model_tracker = (
            getattr(self.cfg, "enable_tracking", False)
            and getattr(self.cfg, "use_model_tracker", True)
        )
        if use_model_tracker:
            results = self.model.track(
                frame,
                conf=self.cfg.conf_threshold,
                imgsz=self.cfg.imgsz,
                verbose=False,
                device=self.cfg.device,
                persist=getattr(self.cfg, "persist_tracks", True),
                tracker=getattr(self.cfg, "tracker", DEFAULT_TRACKER),
            )
        else:
            results = self.model(
                frame,
                conf=self.cfg.conf_threshold,
                imgsz=self.cfg.imgsz,
                verbose=False,
                device=self.cfg.device,
            )

        result = results[0]
        if result.keypoints is None or len(result.keypoints.data) == 0:
            return []

        kpts_all = result.keypoints.data  # [N,17,3]
        n = int(kpts_all.shape[0])

        ids = None
        try:
            if getattr(result, "boxes", None) is not None and getattr(result.boxes, "id", None) is not None:
                ids = result.boxes.id
        except Exception:
            ids = None

        if ids is not None:
            try:
                ids_np = ids.detach().cpu().numpy().astype(int).reshape(-1)
            except Exception:
                ids_np = None
        else:
            ids_np = None

        xyxy_np = None
        conf_np = None
        try:
            if getattr(result, "boxes", None) is not None and getattr(result.boxes, "xyxy", None) is not None:
                xyxy_np = result.boxes.xyxy.detach().cpu().numpy()
            if getattr(result, "boxes", None) is not None and getattr(result.boxes, "conf", None) is not None:
                conf_np = result.boxes.conf.detach().cpu().numpy()
        except Exception:
            xyxy_np = None
            conf_np = None

        detections: List[Dict[str, Any]] = []
        # Không cắt bớt N người ở đây; YOLO tự quyết định số người detect được.
        for i in range(n):
            source_id = int(ids_np[i]) if ids_np is not None and i < len(ids_np) and ids_np[i] >= 0 else None

            kpts_raw = kpts_all[i].detach().cpu().numpy()
            if kpts_raw.shape != (NUM_JOINTS, 3):
                kpts_raw = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
            else:
                kpts_raw = np.nan_to_num(kpts_raw, nan=0.0, posinf=0.0, neginf=0.0)

            kpts_norm = kpts_raw.copy().astype(np.float32)
            kpts_norm[:, 0] /= width
            kpts_norm[:, 1] /= height
            low_conf_mask = kpts_norm[:, 2] < self.cfg.kpt_conf_threshold
            kpts_norm[low_conf_mask] = 0.0
            visible_joints = int((kpts_norm[:, 2] > 0).sum())
            if visible_joints < getattr(self.cfg, "min_visible_joints", 0):
                continue

            bbox = None
            bconf = 1.0
            if xyxy_np is not None and i < len(xyxy_np):
                x1, y1, x2, y2 = xyxy_np[i].tolist()
                if np.isfinite([x1, y1, x2, y2]).all():
                    bbox = (int(x1), int(y1), int(x2), int(y2))
            if conf_np is not None and i < len(conf_np):
                conf_value = float(conf_np[i])
                bconf = conf_value if np.isfinite(conf_value) else 0.0

            detections.append({
                "source_id": source_id,
                "kpts": kpts_norm,
                "bbox": bbox,
                "conf": bconf,
            })

        if getattr(self.cfg, "enable_tracking", False):
            return self._assign_track_ids(detections)

        return [
            {"id": idx, "kpts": det["kpts"], "bbox": det["bbox"], "conf": det["conf"]}
            for idx, det in enumerate(detections)
        ]

    def process_video(
        self,
        video_path: str,
        save_visualization: bool = False,
        output_video_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Xử lý toàn bộ video và trả về keypoint sequence.

        Returns:
            keypoints: np.ndarray shape [T, 17, 3]
                       channels: (x_norm, y_norm, confidence)
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video không tồn tại: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Video: {video_path.name}")
        logger.info(f"  Resolution : {width}x{height}")
        logger.info(f"  FPS        : {original_fps:.1f}")
        logger.info(f"  Frames     : {total_frames}")

        frame_step = 1
        if self.cfg.target_fps and self.cfg.target_fps < original_fps:
            frame_step = max(1, round(original_fps / self.cfg.target_fps))
            logger.info(f"  Downsample : mỗi {frame_step} frames (target {self.cfg.target_fps} fps)")

        writer = None
        if save_visualization:
            out_path = output_video_path or str(
                video_path.with_name(video_path.stem + "_pose" + video_path.suffix)
            )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_fps = self.cfg.target_fps or original_fps
            writer = cv2.VideoWriter(out_path, fourcc, out_fps, (width, height))
            logger.info(f"  Saving visualization to: {out_path}")

        keypoints_list = []
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step != 0:
                    frame_idx += 1
                    continue

                kpts = self._infer_frame(frame, width, height)
                keypoints_list.append(kpts)

                if writer is not None:
                    vis_frame = self._draw_skeleton(frame.copy(), kpts, width, height)
                    writer.write(vis_frame)

                frame_idx += 1

        finally:
            cap.release()
            if writer:
                writer.release()

        if not keypoints_list:
            logger.warning("Video không có frame hợp lệ: %s", video_path)
            return np.zeros((0, NUM_JOINTS, 3), dtype=np.float32)

        keypoints = np.stack(keypoints_list, axis=0)  # [T, 17, 3]

        logger.info(f"Done! Keypoints shape: {keypoints.shape}")
        logger.info(f"  Frames processed : {keypoints.shape[0]}")
        logger.info(f"  Joints           : {keypoints.shape[1]}")
        logger.info(f"  Channels         : (x_norm, y_norm, conf)")

        return keypoints

    def _infer_frame(self, frame: np.ndarray, width: int, height: int) -> np.ndarray:
        if getattr(self.cfg, "enable_tracking", False):
            tracks = self.infer_tracks(frame, width, height)
            if not tracks:
                self._primary_track_id = None
                return np.zeros((NUM_JOINTS, 3), dtype=np.float32)

            track = self._select_primary_track(tracks)
            return track["kpts"].copy()

        results = self.model(
            frame,
            conf=self.cfg.conf_threshold,
            imgsz=self.cfg.imgsz,
            verbose=False,
            device=self.cfg.device,
        )

        result = results[0]

        if result.keypoints is None or len(result.keypoints.data) == 0:
            return np.zeros((NUM_JOINTS, 3), dtype=np.float32)

        person_idx = self._select_main_person(result)
        kpts_raw = result.keypoints.data[person_idx].cpu().numpy()

        if kpts_raw.shape != (NUM_JOINTS, 3):
            logger.warning(f"Unexpected keypoints shape: {kpts_raw.shape}, replacing with zeros.")
            return np.zeros((NUM_JOINTS, 3), dtype=np.float32)

        kpts_norm = kpts_raw.copy().astype(np.float32)
        kpts_norm[:, 0] /= width
        kpts_norm[:, 1] /= height

        low_conf_mask = kpts_norm[:, 2] < self.cfg.kpt_conf_threshold
        kpts_norm[low_conf_mask] = 0.0

        return kpts_norm

    def _select_primary_track(self, tracks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self._primary_track_id is not None:
            for track in tracks:
                if int(track["id"]) == self._primary_track_id:
                    return track

        def track_score(track: Dict[str, Any]):
            kpts = track["kpts"]
            visible_joints = int((kpts[:, 2] > 0).sum())
            conf_sum = float(kpts[:, 2].sum())
            bbox = track.get("bbox")
            bbox_area = 0.0
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                bbox_area = float(max(0, x2 - x1) * max(0, y2 - y1))
            return (visible_joints, conf_sum, bbox_area, float(track.get("conf", 0.0)))

        best_track = max(tracks, key=track_score)
        self._primary_track_id = int(best_track["id"])
        return best_track

    def _assign_track_ids(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        current_tick = self._track_frame_index
        assigned: List[Dict[str, Any]] = []
        used_local_ids = set()

        for det in detections:
            det_state = self._build_track_state(
                det=det,
                current_tick=current_tick,
                source_id=det.get("source_id"),
            )
            source_id = det_state.get("source_id")
            local_id = None

            if (
                getattr(self.cfg, "prefer_source_track_ids", True)
                and source_id is not None
                and int(source_id) not in used_local_ids
            ):
                local_id = int(source_id)
                prev = self._track_memory.get(local_id)
                if prev is not None and current_tick - int(prev.get("last_seen", 0)) > int(getattr(self.cfg, "track_reid_max_missing", 90)):
                    local_id = None

            if local_id is None:
                local_id = self._match_source_track(source_id, used_local_ids, current_tick)

            if local_id is None:
                local_id = self._match_existing_track(
                    det_state=det_state,
                    used_local_ids=used_local_ids,
                    current_tick=current_tick,
                    allow_reid=False,
                )

            if local_id is None:
                local_id = self._match_existing_track(
                    det_state=det_state,
                    used_local_ids=used_local_ids,
                    current_tick=current_tick,
                    allow_reid=True,
                )

            if local_id is None:
                local_id = self._allocate_local_track_id(used_local_ids)

            out_track = {
                "id": int(local_id),
                "kpts": det["kpts"],
                "bbox": det.get("bbox"),
                "conf": float(det.get("conf", 0.0)),
            }
            assigned.append(out_track)
            used_local_ids.add(int(local_id))

            if source_id is not None:
                self._raw_to_local_track_id[int(source_id)] = int(local_id)

            self._track_memory[int(local_id)] = det_state

        self._cleanup_track_memory(current_tick)
        return assigned

    def _allocate_local_track_id(self, used_local_ids: set) -> int:
        while (
            self._next_track_id in used_local_ids
            or self._next_track_id in self._track_memory
            or self._next_track_id in self._raw_to_local_track_id.values()
        ):
            self._next_track_id += 1
        local_id = int(self._next_track_id)
        self._next_track_id += 1
        return local_id

    def _build_track_state(
        self,
        det: Dict[str, Any],
        current_tick: int,
        source_id: Optional[int],
    ) -> Dict[str, Any]:
        kpts = det["kpts"].copy()
        bbox = det.get("bbox")
        return {
            "bbox": bbox,
            "kpts": kpts,
            "conf": float(det.get("conf", 0.0)),
            "last_seen": current_tick,
            "source_id": source_id,
            "center": self._keypoint_center(kpts),
            "scale": self._pose_scale(kpts),
            "pose_feature": self._extract_pose_feature(kpts),
        }

    def _match_source_track(
        self,
        source_id: Optional[int],
        used_local_ids: set,
        current_tick: int,
    ) -> Optional[int]:
        if source_id is None:
            return None

        local_id = self._raw_to_local_track_id.get(int(source_id))
        if local_id is None or local_id in used_local_ids:
            return None

        prev = self._track_memory.get(int(local_id))
        if prev is None:
            return None

        reid_max_missing = max(
            int(getattr(self.cfg, "track_max_missing", 12)),
            int(getattr(self.cfg, "track_reid_max_missing", 90)),
        )
        if current_tick - int(prev.get("last_seen", 0)) > reid_max_missing:
            return None
        return int(local_id)

    def _match_existing_track(
        self,
        det_state: Dict[str, Any],
        used_local_ids: set,
        current_tick: int,
        allow_reid: bool,
    ) -> Optional[int]:
        active_missing = max(1, int(getattr(self.cfg, "track_max_missing", 12)))
        reid_max_missing = max(
            active_missing,
            int(getattr(self.cfg, "track_reid_max_missing", 90)),
        )
        feature_threshold = float(getattr(self.cfg, "track_reid_feature_threshold", 0.35))
        center_threshold = float(getattr(self.cfg, "track_center_threshold", 0.12))
        reid_center_threshold = float(getattr(self.cfg, "track_reid_center_threshold", 0.28))
        scale_threshold = float(getattr(self.cfg, "track_reid_scale_threshold", 0.8))
        iou_threshold = float(getattr(self.cfg, "track_iou_threshold", 0.2))

        best_cost = float("inf")
        best_local_id = None

        for local_id, prev in self._track_memory.items():
            if local_id in used_local_ids:
                continue

            age = current_tick - int(prev.get("last_seen", 0))
            if age < 0:
                continue
            if not allow_reid and age > active_missing:
                continue
            if allow_reid and (age <= active_missing or age > reid_max_missing):
                continue

            pose_dist = self._pose_feature_distance(
                det_state.get("pose_feature"),
                prev.get("pose_feature"),
            )
            center_dist = self._center_distance(
                det_state.get("center"),
                prev.get("center"),
            )
            scale_delta = self._scale_delta(
                det_state.get("scale"),
                prev.get("scale"),
            )
            iou = self._bbox_iou(det_state.get("bbox"), prev.get("bbox"))

            if not allow_reid:
                if (
                    iou < iou_threshold
                    and center_dist > center_threshold
                    and pose_dist > feature_threshold
                ):
                    continue
                pose_term = pose_dist if np.isfinite(pose_dist) else feature_threshold
                center_term = center_dist if np.isfinite(center_dist) else center_threshold
                cost = (
                    0.45 * max(0.0, 1.0 - iou)
                    + 0.35 * pose_term
                    + 0.20 * center_term
                )
            else:
                dynamic_center_threshold = reid_center_threshold * (
                    1.0 + min(age, reid_max_missing) / max(active_missing, 1)
                )
                if (
                    pose_dist > feature_threshold
                    or center_dist > dynamic_center_threshold
                    or scale_delta > scale_threshold
                ):
                    continue
                cost = (
                    0.60 * pose_dist
                    + 0.20 * center_dist
                    + 0.10 * scale_delta
                    + 0.10 * min(age / max(reid_max_missing, 1), 1.0)
                )

            if cost < best_cost:
                best_cost = cost
                best_local_id = int(local_id)

        return best_local_id

    def _cleanup_track_memory(self, current_tick: int):
        max_missing = max(
            int(getattr(self.cfg, "track_max_missing", 12)),
            int(getattr(self.cfg, "track_reid_max_missing", 90)),
        )
        stale_local_ids = [
            int(local_id)
            for local_id, track in self._track_memory.items()
            if current_tick - int(track.get("last_seen", 0)) > max_missing
        ]
        if not stale_local_ids:
            return

        stale_local_id_set = set(stale_local_ids)
        for local_id in stale_local_ids:
            self._track_memory.pop(local_id, None)
            if self._primary_track_id == local_id:
                self._primary_track_id = None

        stale_sources = [
            source_id
            for source_id, local_id in self._raw_to_local_track_id.items()
            if local_id in stale_local_id_set
        ]
        for source_id in stale_sources:
            self._raw_to_local_track_id.pop(source_id, None)

    @staticmethod
    def _bbox_iou(
        bbox_a: Optional[Tuple[int, int, int, int]],
        bbox_b: Optional[Tuple[int, int, int, int]],
    ) -> float:
        if bbox_a is None or bbox_b is None:
            return 0.0

        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = float(inter_w * inter_h)
        if inter_area <= 0:
            return 0.0

        area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
        area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    @staticmethod
    def _keypoint_center(kpts: np.ndarray) -> Optional[np.ndarray]:
        valid = kpts[kpts[:, 2] > 0][:, :2]
        if len(valid) == 0:
            return None
        return valid.mean(axis=0).astype(np.float32)

    @staticmethod
    def _pose_scale(kpts: np.ndarray) -> float:
        valid = kpts[kpts[:, 2] > 0][:, :2]
        if len(valid) < 2:
            return 1.0
        span = valid.max(axis=0) - valid.min(axis=0)
        diag = float(np.linalg.norm(span))
        return max(diag, 1e-3)

    def _extract_pose_feature(self, kpts: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        center = self._keypoint_center(kpts)
        if center is None:
            return None

        mask = (kpts[:, 2] > 0)
        if int(mask.sum()) < int(getattr(self.cfg, "track_reid_min_overlap_joints", 5)):
            return None

        scale = self._pose_scale(kpts)
        coords = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
        coords[mask] = (kpts[mask, :2] - center) / scale
        conf = np.clip(kpts[:, 2], 0.0, 1.0).astype(np.float32)

        return {
            "coords": coords,
            "mask": mask.astype(np.float32),
            "conf": conf,
        }

    def _pose_feature_distance(
        self,
        feat_a: Optional[Dict[str, np.ndarray]],
        feat_b: Optional[Dict[str, np.ndarray]],
    ) -> float:
        if feat_a is None or feat_b is None:
            return float("inf")

        overlap = (feat_a["mask"] > 0) & (feat_b["mask"] > 0)
        overlap_count = int(overlap.sum())
        if overlap_count < int(getattr(self.cfg, "track_reid_min_overlap_joints", 5)):
            return float("inf")

        diffs = np.linalg.norm(feat_a["coords"][overlap] - feat_b["coords"][overlap], axis=1)
        weights = np.minimum(feat_a["conf"][overlap], feat_b["conf"][overlap])
        weights = np.clip(weights, 0.05, 1.0)
        mean_dist = float((diffs * weights).sum() / max(weights.sum(), 1e-6))
        visibility_penalty = abs(float(feat_a["mask"].sum()) - float(feat_b["mask"].sum())) / NUM_JOINTS
        return mean_dist + 0.1 * visibility_penalty

    @staticmethod
    def _center_distance(
        center_a: Optional[np.ndarray],
        center_b: Optional[np.ndarray],
    ) -> float:
        if center_a is None or center_b is None:
            return float("inf")
        return float(np.linalg.norm(center_a - center_b))

    @staticmethod
    def _scale_delta(scale_a: Optional[float], scale_b: Optional[float]) -> float:
        if scale_a is None or scale_b is None:
            return float("inf")
        scale_a = max(float(scale_a), 1e-6)
        scale_b = max(float(scale_b), 1e-6)
        return abs(float(np.log(scale_a / scale_b)))

    def _select_main_person(self, result) -> int:
        if len(result.keypoints.data) == 1:
            return 0
        conf_sums = result.keypoints.data[:, :, 2].sum(dim=1).cpu().numpy()
        return int(np.argmax(conf_sums))

    # ── Visualization ────────────────────────

    def _draw_skeleton(self, frame, kpts_norm, width, height):
        if len(kpts_norm) == 0 or kpts_norm.shape[0] < NUM_JOINTS:
            return frame

        kpts_px = kpts_norm.copy()
        kpts_px[:, 0] *= width
        kpts_px[:, 1] *= height

        for p1_idx, p2_idx in SKELETON_PAIRS:
            p1, p2 = kpts_px[p1_idx], kpts_px[p2_idx]
            if p1[2] == 0 or p2[2] == 0:
                continue
            cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                     color=(0, 255, 0), thickness=2)

        for kpt in kpts_px:
            if kpt[2] == 0:
                continue
            cv2.circle(frame, (int(kpt[0]), int(kpt[1])), radius=4,
                       color=(0, 0, 255), thickness=-1)

        return frame

    # ── Utilities ────────────────────────────

    def save_keypoints(self, keypoints: np.ndarray, save_path: str):
        np.save(save_path, keypoints)
        logger.info(f"Keypoints saved to: {save_path} | shape: {keypoints.shape}")

    def load_keypoints(self, load_path: str) -> np.ndarray:
        keypoints = np.load(load_path)
        logger.info(f"Keypoints loaded from: {load_path} | shape: {keypoints.shape}")
        return keypoints

    def get_summary(self, keypoints: np.ndarray) -> dict:
        T, V, C = keypoints.shape
        conf = keypoints[:, :, 2]
        missing_frames = int((conf.sum(axis=1) == 0).sum())
        return {
            "total_frames": T,
            "num_joints": V,
            "channels": "(x_norm, y_norm, confidence)",
            "missing_frames": missing_frames,
            "missing_frames_pct": f"{missing_frames / T * 100:.1f}%",
            "mean_confidence": float(conf[conf > 0].mean()) if (conf > 0).any() else 0.0,
        }


# ──────────────────────────────────────────────
# Quick Test
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pose_estimator.py <video_path> [--vis]")
        sys.exit(1)

    video_path = sys.argv[1]
    save_vis = "--vis" in sys.argv

    config = PoseEstimatorConfig(
        model_size=DEFAULT_POSE_MODEL_SIZE,
        device="cuda",
        conf_threshold=0.5,
        kpt_conf_threshold=0.3,
        max_persons=1,
        target_fps=15,
    )

    estimator = PoseEstimator(config)
    keypoints = estimator.process_video(video_path, save_visualization=save_vis)

    out_npy = video_path.replace(".mp4", "_keypoints.npy").replace(".avi", "_keypoints.npy")
    estimator.save_keypoints(keypoints, out_npy)

    summary = estimator.get_summary(keypoints)
    print("\n── Keypoints Summary ──────────────────")
    for k, v in summary.items():
        print(f"  {k:<25}: {v}")
    print("───────────────────────────────────────")
    print(f"\nOutput shape: {keypoints.shape}  ->  [T={keypoints.shape[0]}, V=17, C=3]")
    print("Sẵn sàng cho bước tiếp theo: Input Adjustment!")
