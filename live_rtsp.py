"""
live_rtsp.py
------------
Run the real-time camera pipeline:
    RTSP/Webcam -> YOLOv8-Pose(+tracking) -> ST-GCN -> FALL/NORMAL overlay

Examples:
    python3 live_rtsp.py --source rtsp://<user>:<pass>@<camera-ip>:554/stream1
    python3 live_rtsp.py --source rtsp://<user>:<pass>@<camera-ip>:554/stream1 --display
    python3 live_rtsp.py --source 0 --device cuda --out live_output.mp4
"""

import sys
import time
import argparse
import threading
from pathlib import Path
from collections import defaultdict, deque
from http import server
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from alert_manager import AlertManager
from gcn import MAX_FRAMES
from infer import FallDetector, majority_vote_history_frames
from pose import DEFAULT_TRACKER, PoseEstimator, PoseEstimatorConfig, SKELETON_PAIRS


BASE_DIR = Path(__file__).resolve().parent

COLOR_NORMAL = (0, 200, 0)
COLOR_FALLING = (150, 190, 123)
COLOR_LYING = (0, 165, 255)
COLOR_JOINT = (255, 220, 50)
LABEL_MAP = {0: "NORMAL", 1: "FALLING", 2: "LYING"}
COLOR_MAP = {0: COLOR_NORMAL, 1: COLOR_FALLING, 2: COLOR_LYING}


def update_local_alert_state(state: dict, class_id: int) -> bool:
    triggered = False

    if class_id == 1:
        state["fall_count"] += 1
        state["lying_count"] = 0
        if state["fall_count"] >= state["min_fall"]:
            state["has_fallen"] = True
            state["is_alerted"] = False
    elif class_id == 2:
        state["fall_count"] = 0
        state["lying_count"] += 1
        if state["has_fallen"] and state["lying_count"] >= state["min_lying"] and not state["is_alerted"]:
            state["is_alerted"] = True
            state["has_fallen"] = False
            triggered = True
    else:
        state["fall_count"] = 0
        state["lying_count"] = 0
        state["has_fallen"] = False

    return triggered


class LocalAlertNotifier:
    def __init__(self, save_dir: Path, banner_seconds: float = 3.0):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.banner_seconds = max(0.5, float(banner_seconds))
        self.last_event = None

    def trigger(self, frame, track_id: int, class_id: int, confidence: float):
        ts = time.strftime("%Y%m%d_%H%M%S")
        label = LABEL_MAP.get(int(class_id), str(class_id))
        out_path = self.save_dir / f"alert_{ts}_id{int(track_id)}_{label.lower()}.jpg"
        cv2.imwrite(str(out_path), frame)
        self.last_event = {
            "track_id": int(track_id),
            "class_id": int(class_id),
            "confidence": float(confidence),
            "path": str(out_path),
            "expires_at": time.time() + self.banner_seconds,
        }
        print("\a", end="", flush=True)
        print(
            f"[local-alert] ID {int(track_id)} {label} {float(confidence) * 100:.1f}% "
            f"saved={out_path}"
        )
        return self.last_event


class TrackStateSmoother:
    def __init__(
        self,
        fall_hold_frames: int = 3,
        fall_enter_count: int = 1,
        lying_enter_count: int = 2,
        normal_enter_count: int = 2,
    ):
        self.fall_hold_frames = max(0, int(fall_hold_frames))
        self.fall_enter_count = max(1, int(fall_enter_count))
        self.lying_enter_count = max(1, int(lying_enter_count))
        self.normal_enter_count = max(1, int(normal_enter_count))
        self.state = 0
        self.fall_count = 0
        self.lying_count = 0
        self.normal_count = 0
        self.hold_remaining = 0

    def update(self, predicted_class: int) -> int:
        predicted_class = int(predicted_class)

        if predicted_class == 1:
            self.fall_count += 1
            self.lying_count = 0
            self.normal_count = 0
            if self.fall_count >= self.fall_enter_count:
                self.state = 1
                self.hold_remaining = self.fall_hold_frames
            return int(self.state)

        if predicted_class == 2:
            self.lying_count += 1
            self.fall_count = 0
            self.normal_count = 0
            if self.state == 1 and self.hold_remaining > 0:
                self.hold_remaining -= 1
                return 1
            if self.lying_count >= self.lying_enter_count:
                self.state = 2
            return int(self.state)

        self.normal_count += 1
        self.fall_count = 0
        self.lying_count = 0
        if self.normal_count >= self.normal_enter_count:
            self.state = 0
            self.hold_remaining = 0
        return int(self.state)


def visible_joint_count(kpts: np.ndarray) -> int:
    return int((kpts[:, 2] > 0).sum())


def clear_track_runtime_state(
    tid: int,
    kpt_buffers: dict,
    last_kpts_by_id: dict,
    last_bbox_by_id: dict,
    pose_ticks: dict,
    track_last_seen: dict,
    class_by_id: dict,
    conf_by_id: dict,
    alert_mgrs: dict,
    state_smoothers: dict,
    local_alert_states: dict,
):
    kpt_buffers.pop(tid, None)
    last_kpts_by_id.pop(tid, None)
    last_bbox_by_id.pop(tid, None)
    pose_ticks.pop(tid, None)
    track_last_seen.pop(tid, None)
    class_by_id.pop(tid, None)
    conf_by_id.pop(tid, None)
    alert_mgrs.pop(tid, None)
    state_smoothers.pop(tid, None)
    local_alert_states.pop(tid, None)


class MjpegBroadcaster:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._jpeg = None
        self._frame_id = 0
        self._server = None
        self._thread = None

    def start(self):
        broadcaster = self

        class Handler(server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Live Fall Detection</title>
  <style>
    body {{ margin: 0; background: #0b0f14; color: #e5e7eb; font-family: sans-serif; }}
    .wrap {{ padding: 12px; }}
    .title {{ font-size: 18px; margin-bottom: 10px; }}
    img {{ width: 100%; max-width: 1280px; height: auto; border: 1px solid #1f2937; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="title">Live Fall Detection Stream</div>
    <img src="/stream.mjpg" alt="live stream">
  </div>
</body>
</html>"""
                    payload = html.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last_sent = -1
                    try:
                        while True:
                            with broadcaster._condition:
                                broadcaster._condition.wait_for(lambda: broadcaster._frame_id != last_sent)
                                frame_id = broadcaster._frame_id
                                jpeg = broadcaster._jpeg
                            if jpeg is None:
                                continue

                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                            last_sent = frame_id
                    except (BrokenPipeError, ConnectionResetError):
                        return

                self.send_error(404)

            def log_message(self, fmt, *args):
                return

        self._server = server.ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def publish(self, frame, jpeg_quality: int = 80):
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return
        with self._condition:
            self._jpeg = encoded.tobytes()
            self._frame_id += 1
            self._condition.notify_all()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None


class ThreadedCamera:
    def __init__(self, source, backend):
        self.capture = cv2.VideoCapture(source, backend)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.status = False
        self.frame = None
        self.stopped = False

        if self.capture.isOpened():
            self.status, self.frame = self.capture.read()
            self.thread = threading.Thread(target=self.update, daemon=True)
            self.thread.start()

    def update(self):
        while not self.stopped:
            if self.capture.isOpened():
                self.capture.grab()
                self.status, self.frame = self.capture.retrieve()
            time.sleep(0.01)

    def read(self):
        return self.status, self.frame

    def isOpened(self):
        return self.capture.isOpened()

    def get(self, prop_id):
        return self.capture.get(prop_id)

    def release(self):
        self.stopped = True
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.capture.release()


def resolve_device(device: str = "auto") -> str:
    device = (device or "auto").lower()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but torch.cuda.is_available() is False.")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Invalid device: {device}")


def infer_pose_model_size(pose_model_path: Path) -> str:
    name = pose_model_path.name.lower()
    for size in ("n", "s", "m", "l", "x"):
        if f"yolov8{size}-pose" in name:
            return size
    return "n"


def resolve_pose_model_path(explicit_path: str = None, prefer_trt: bool = False) -> Path:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())

    pt_first = [
        BASE_DIR / "yolov8m-pose.pt",
        BASE_DIR / "yolov8n-pose.pt",
        BASE_DIR / "yolov8m-pose.engine",
        BASE_DIR / "yolov8n-pose.engine",
    ]
    trt_first = [
        BASE_DIR / "yolov8m-pose.engine",
        BASE_DIR / "yolov8n-pose.engine",
        BASE_DIR / "yolov8m-pose.pt",
        BASE_DIR / "yolov8n-pose.pt",
    ]
    candidates.extend(pt_first if not prefer_trt else trt_first)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Could not find a local pose model. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def resolve_detector_weights(explicit_path: str = None, prefer_trt: bool = True) -> Path:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())

    trt_first = [
        BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.engine",
        BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.pt",
        BASE_DIR / "checkpoints" / "le2i_v1_2" / "best.pt",
    ]
    pt_first = [
        BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.pt",
        BASE_DIR / "checkpoints" / "le2i_v1_2" / "best.pt",
        BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.engine",
    ]
    candidates.extend(trt_first if prefer_trt else pt_first)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Could not find detector weights. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def resolve_pose_imgsz(pose_model_path: Path, requested_imgsz: int) -> int:
    requested_imgsz = int(requested_imgsz or 0)
    if requested_imgsz > 0:
        return requested_imgsz
    return 640


def draw_skeleton(frame, kpts_norm, width, height, color):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    for p1_idx, p2_idx in SKELETON_PAIRS:
        p1, p2 = kpts_px[p1_idx], kpts_px[p2_idx]
        if p1[2] == 0 or p2[2] == 0:
            continue
        if (int(p1[0]) == 0 and int(p1[1]) == 0) or (int(p2[0]) == 0 and int(p2[1]) == 0):
            continue
        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 2)
    for kpt in kpts_px:
        if kpt[2] == 0:
            continue
        if int(kpt[0]) == 0 and int(kpt[1]) == 0:
            continue
        cv2.circle(frame, (int(kpt[0]), int(kpt[1])), 4, COLOR_JOINT, -1)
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
        return arr[(arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)]

    xs_f = iqr_clip(xs)
    ys_f = iqr_clip(ys)
    if len(xs_f) == 0 or len(ys_f) == 0:
        return None

    x1 = max(0, int(xs_f.min()) - padding)
    y1 = max(0, int(ys_f.min()) - padding)
    x2 = min(width - 1, int(xs_f.max()) + padding)
    y2 = min(height - 1, int(ys_f.max()) + padding)
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return None
    return (x1, y1, x2, y2)


def draw_bbox(frame, bbox, label, confidence, class_id):
    if bbox is None:
        return frame

    x1, y1, x2, y2 = bbox
    color = COLOR_MAP.get(class_id, COLOR_NORMAL)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    tag = f"{label}  {confidence * 100:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)
    pad = 6
    tag_h = th + baseline + pad * 2
    ty1 = y1 - tag_h if y1 >= tag_h else y1
    ty2 = ty1 + tag_h
    tx2 = min(x1 + tw + pad * 2, frame.shape[1] - 1)

    cv2.rectangle(frame, (x1, ty1), (tx2, ty2), color, -1)
    cv2.putText(
        frame,
        tag,
        (x1 + pad, ty2 - baseline - pad),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return frame


def draw_fps(frame, fps):
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (frame.shape[1] - 140, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame


def color_for_track_id(tid: int):
    palette = [
        (0, 200, 0), (0, 0, 255), (0, 165, 255), (255, 0, 255), (255, 255, 0),
        (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 255),
    ]
    return palette[int(tid) % len(palette)]


def build_gstreamer_pipeline(rtsp_url: str, latency_ms: int) -> str:
    return (
        f"rtspsrc location={rtsp_url} protocols=tcp latency={latency_ms} drop-on-latency=true ! "
        "rtph264depay ! h264parse ! nvv4l2decoder ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def validate_rtsp_source(source: str):
    parsed = urlparse(source)
    hostname = (parsed.hostname or "").strip().lower()
    placeholder_hosts = {"ip", "camera-ip", "<camera-ip>", "example", "example.com"}
    if not hostname:
        raise ValueError(f"Invalid RTSP URL, missing hostname: {source}")
    if hostname in placeholder_hosts:
        raise ValueError(
            "RTSP source is using a placeholder hostname. "
            "Replace it with the real camera IP or DNS name."
        )


def open_camera(source: str, latency_ms: int, preferred_backend: str):
    parsed_source = parse_source(source)
    is_rtsp = isinstance(parsed_source, str) and parsed_source.startswith("rtsp://")
    if is_rtsp:
        validate_rtsp_source(parsed_source)

    attempts = []
    if is_rtsp:
        if preferred_backend in ("auto", "gstreamer"):
            attempts.append(("gstreamer", build_gstreamer_pipeline(parsed_source, latency_ms), cv2.CAP_GSTREAMER))
        if preferred_backend in ("auto", "ffmpeg", "gstreamer"):
            attempts.append(("ffmpeg", parsed_source, cv2.CAP_FFMPEG))
        attempts.append(("opencv", parsed_source, cv2.CAP_ANY))
    else:
        if preferred_backend in ("auto", "opencv", "ffmpeg", "gstreamer"):
            attempts.append(("opencv", parsed_source, cv2.CAP_ANY))
        if isinstance(parsed_source, str):
            attempts.append(("ffmpeg", parsed_source, cv2.CAP_FFMPEG))

    last_cap = None
    for backend_name, open_source, backend in attempts:
        cap = ThreadedCamera(open_source, backend)
        if cap.isOpened():
            return cap, backend_name
        last_cap = cap
        cap.release()

    return last_cap, "failed"


def track_score(track):
    kpts = track["kpts"]
    visible_joints = int((kpts[:, 2] > 0).sum())
    bbox = track.get("bbox")
    bbox_area = 0
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    return (visible_joints, bbox_area, float(track.get("conf", 0.0)))


def limit_tracks(tracks, max_persons: int):
    if max_persons <= 0 or len(tracks) <= max_persons:
        return tracks
    return sorted(tracks, key=track_score, reverse=True)[:max_persons]


def create_writer(out_path: str, fps: float, width: int, height: int):
    if not out_path:
        return None
    out_path = str(Path(out_path).expanduser())
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {out_path}")
    return writer


def predict_track_state(
    detector,
    keypoint_sequence,
    full_window_frames: int,
    min_sequence_frames: int,
    step_frames: int,
    vote_windows: int,
):
    seq_len = int(len(keypoint_sequence))
    required_frames = max(int(full_window_frames), int(min_sequence_frames))
    if seq_len < required_frames:
        return None
    window = max(1, int(full_window_frames))
    result = detector.predict_majority_vote(
        keypoint_sequence,
        window_size=window,
        step=step_frames,
        max_windows=vote_windows,
    )
    result["window"] = int(window)
    result["history_frames"] = int(min(seq_len, majority_vote_history_frames(window, step_frames, vote_windows)))
    return result


def confidence_for_class(result: dict, class_id: int) -> float:
    label = LABEL_MAP.get(int(class_id), "")
    try:
        return float(result.get("probabilities", {}).get(label, result.get("confidence", 0.0)))
    except Exception:
        return float(result.get("confidence", 0.0))


def format_probabilities(result: dict) -> str:
    probabilities = result.get("probabilities", {})
    return " ".join(
        f"{label}={float(probabilities.get(label, 0.0)):.2f}"
        for label in ("NORMAL", "FALLING", "LYING")
    )


def load_models(args):
    device = resolve_device(args.device)
    prefer_trt = bool(args.prefer_trt and device == "cuda")

    pose_model_path = resolve_pose_model_path(args.pose_model, prefer_trt=prefer_trt)
    pose_model_size = infer_pose_model_size(pose_model_path)
    pose_imgsz = resolve_pose_imgsz(pose_model_path, args.pose_imgsz)
    detector_weights = resolve_detector_weights(args.weights, prefer_trt=prefer_trt)

    estimator = PoseEstimator(PoseEstimatorConfig(
        model_size=pose_model_size,
        model_path=str(pose_model_path),
        device=device,
        conf_threshold=args.pose_conf,
        kpt_conf_threshold=args.kpt_conf,
        max_persons=args.max_persons,
        target_fps=None,
        imgsz=pose_imgsz,
        use_tensorrt=pose_model_path.suffix == ".engine",
        enable_tracking=True,
        tracker=DEFAULT_TRACKER,
        persist_tracks=True,
    ))
    detector = FallDetector(
        weights_path=str(detector_weights),
        device=device,
        threshold=args.cls_threshold,
        max_frames=args.window_frames,
    )

    return device, pose_model_path, detector_weights, pose_imgsz, estimator, detector


def run_live(args):
    device, pose_model_path, detector_weights, pose_imgsz, estimator, detector = load_models(args)
    broadcaster = None

    print("\n" + "=" * 60)
    print("  Live RTSP / Camera Fall Detection")
    print("=" * 60)
    print(f"  Source         : {args.source}")
    print(f"  Device         : {device}")
    print(f"  Pose model     : {pose_model_path}")
    print(f"  Detector       : {detector_weights}")
    print(f"  Pose imgsz     : {pose_imgsz}")
    print(f"  Process FPS    : {args.process_fps}")
    print(f"  Pose stride    : {args.pose_stride}")
    print(f"  Step frames    : {args.step}")
    print(f"  Max persons    : {args.max_persons}")
    print(f"  Display        : {args.display}")
    print(f"  HTTP stream    : {'enabled' if args.http_port > 0 else 'disabled'}")
    print(f"  Output         : {args.out or 'disabled'}")
    print("=" * 60 + "\n")

    cap = None
    writer = None
    window_name = "Live Fall Detection"
    display_enabled = args.display
    local_notifier = None
    local_alert_event = None
    if display_enabled:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except cv2.error:
            print("[warn] OpenCV display is unavailable. Continuing without --display.")
            display_enabled = False

    if args.enable_local_alert:
        local_notifier = LocalAlertNotifier(
            save_dir=Path(args.local_alert_dir).expanduser(),
            banner_seconds=args.local_alert_banner_sec,
        )

    if args.http_port > 0:
        broadcaster = MjpegBroadcaster(args.http_host, args.http_port)
        broadcaster.start()
        print(f"[info] HTTP stream   : http://{args.http_host}:{args.http_port}/")

    try:
        cap, backend = open_camera(args.source, args.rtsp_latency_ms, args.backend)
        if not cap or not cap.isOpened():
            raise RuntimeError(f"Could not open camera source: {args.source}")

        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError("Camera opened but did not return an initial frame.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(frame.shape[1])
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(frame.shape[0])
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        source_fps = source_fps if source_fps and source_fps > 0 else float(args.process_fps)

        writer = create_writer(args.out, source_fps, width, height)

        print(f"[info] Camera backend: {backend}")
        print(f"[info] Frame size    : {width}x{height}")
        print(f"[info] Source FPS    : {source_fps:.2f}")

        history_frames = majority_vote_history_frames(args.window_frames, args.step, args.vote_windows)
        required_sequence_frames = max(int(args.window_frames), int(args.min_sequence_frames))
        buffer_frames = max(history_frames, required_sequence_frames)
        kpt_buffers = defaultdict(lambda: deque(maxlen=buffer_frames))
        last_kpts_by_id = {}
        last_bbox_by_id = {}
        pose_ticks = defaultdict(int)
        track_last_seen = {}
        class_by_id = defaultdict(int)
        conf_by_id = defaultdict(lambda: 1.0)
        alert_mgrs = {}
        state_smoothers = {}
        local_alert_states = defaultdict(lambda: {
            "fall_count": 0,
            "lying_count": 0,
            "has_fallen": False,
            "is_alerted": False,
            "min_fall": int(args.min_fall),
            "min_lying": int(args.min_lying),
        })

        frame_idx = 0
        process_idx = 0
        processed_frames = 0
        pose_cycle_idx = 0
        last_process_ts = 0.0
        start_ts = time.time()
        last_status_ts = 0.0
        current_best_tid = None
        current_best_class = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            now = time.perf_counter()
            if now - last_process_ts < (1.0 / max(args.process_fps, 1.0)):
                frame_idx += 1
                continue
            last_process_ts = now

            should_run_pose = (process_idx % max(args.pose_stride, 1) == 0)
            current_tracks = []

            if should_run_pose:
                pose_cycle_idx += 1
                try:
                    tracks = estimator.infer_tracks(frame, width, height)
                except Exception as exc:
                    if pose_model_path.suffix == ".engine" and "Supplied binding dimension" in str(exc):
                        raise RuntimeError(
                            "Pose TensorRT engine dang dung co input shape co dinh. "
                            "Hay chay lai voi --pose-imgsz 640, "
                            "hoac doi sang model .pt bang --pose-model /home/asilla/STGCN/yolov8m-pose.pt --pose-imgsz 640."
                        ) from exc
                    raise
                current_tracks = limit_tracks(tracks, args.max_persons)
                current_track_ids = {int(tr["id"]) for tr in current_tracks}

                missing_now_ids = [
                    tid for tid in list(last_kpts_by_id.keys())
                    if tid not in current_track_ids
                ]
                for tid in missing_now_ids:
                    clear_track_runtime_state(
                        tid=tid,
                        kpt_buffers=kpt_buffers,
                        last_kpts_by_id=last_kpts_by_id,
                        last_bbox_by_id=last_bbox_by_id,
                        pose_ticks=pose_ticks,
                        track_last_seen=track_last_seen,
                        class_by_id=class_by_id,
                        conf_by_id=conf_by_id,
                        alert_mgrs=alert_mgrs,
                        state_smoothers=state_smoothers,
                        local_alert_states=local_alert_states,
                    )

                for tr in current_tracks:
                    tid = int(tr["id"])
                    kpts = tr["kpts"]
                    visible_joints = visible_joint_count(kpts)
                    last_kpts_by_id[tid] = kpts
                    last_bbox_by_id[tid] = tr.get("bbox")
                    track_last_seen[tid] = pose_cycle_idx

                    if visible_joints < args.min_stgcn_joints:
                        kpt_buffers.pop(tid, None)
                        pose_ticks.pop(tid, None)
                        class_by_id.pop(tid, None)
                        conf_by_id.pop(tid, None)
                        alert_mgrs.pop(tid, None)
                        state_smoothers.pop(tid, None)
                        local_alert_states.pop(tid, None)
                        if args.debug_probs:
                            print(
                                f"[stgcn-skip] id={tid} visible_joints={visible_joints} "
                                f"min_required={args.min_stgcn_joints}"
                            )
                        continue

                    kpt_buffers[tid].append(kpts)
                    pose_ticks[tid] += 1

                    if tid not in alert_mgrs:
                        alert_mgrs[tid] = AlertManager(
                            min_fall_frames=args.min_fall,
                            min_lying_frames=args.min_lying,
                        )
                    if args.enable_smoothing and tid not in state_smoothers:
                        state_smoothers[tid] = TrackStateSmoother(
                            fall_hold_frames=args.fall_hold_frames,
                            fall_enter_count=args.fall_enter_count,
                            lying_enter_count=args.lying_enter_count,
                            normal_enter_count=args.normal_enter_count,
                        )

                    if pose_ticks[tid] % max(args.step, 1) == 0 and len(kpt_buffers[tid]) >= required_sequence_frames:
                        buf = np.stack(list(kpt_buffers[tid]), axis=0)
                        result = predict_track_state(
                            detector=detector,
                            keypoint_sequence=buf,
                            full_window_frames=args.window_frames,
                            min_sequence_frames=required_sequence_frames,
                            step_frames=args.step,
                            vote_windows=args.vote_windows,
                        )
                        if result is None:
                            continue
                        raw_class = int(result["predicted_class"])
                        output_class = raw_class
                        if args.enable_smoothing:
                            output_class = int(state_smoothers[tid].update(output_class))
                        class_by_id[tid] = output_class
                        conf_by_id[tid] = confidence_for_class(result, output_class)

                        if args.debug_probs:
                            print(
                                f"[stgcn] id={tid} raw={LABEL_MAP.get(raw_class, raw_class)} "
                                f"smooth={LABEL_MAP.get(output_class, output_class)} "
                                f"window={result.get('window', '-')}"
                                f" vote_windows={result.get('num_windows', 1)}"
                                f" conf={conf_by_id[tid]:.2f} {format_probabilities(result)}"
                            )

                        if args.enable_alerts:
                            triggered = alert_mgrs[tid].update(class_id=class_by_id[tid], frame=frame.copy())
                            if triggered:
                                print(f"[alert] ID {tid} triggered alert.")

                        if args.enable_local_alert:
                            local_triggered = update_local_alert_state(local_alert_states[tid], class_by_id[tid])
                            if local_triggered and local_notifier is not None:
                                local_alert_event = local_notifier.trigger(
                                    frame=frame.copy(),
                                    track_id=tid,
                                    class_id=class_by_id[tid],
                                    confidence=conf_by_id[tid],
                                )

                stale_ids = [
                    tid
                    for tid, last_seen in list(track_last_seen.items())
                    if pose_cycle_idx - last_seen > estimator.cfg.track_max_missing
                ]
                for tid in stale_ids:
                    clear_track_runtime_state(
                        tid=tid,
                        kpt_buffers=kpt_buffers,
                        last_kpts_by_id=last_kpts_by_id,
                        last_bbox_by_id=last_bbox_by_id,
                        pose_ticks=pose_ticks,
                        track_last_seen=track_last_seen,
                        class_by_id=class_by_id,
                        conf_by_id=conf_by_id,
                        alert_mgrs=alert_mgrs,
                        state_smoothers=state_smoothers,
                        local_alert_states=local_alert_states,
                    )

                if current_tracks:
                    priority = {1: 2, 2: 1, 0: 0}
                    current_best_tid = max(
                        (int(tr["id"]) for tr in current_tracks),
                        key=lambda tid: priority.get(int(class_by_id[tid]), 0),
                    )
                    current_best_class = int(class_by_id[current_best_tid])
                else:
                    current_best_tid = None
                    current_best_class = 0

            for tid, kpts in list(last_kpts_by_id.items()):
                class_id = int(class_by_id[tid])
                conf = float(conf_by_id[tid])
                bbox = last_bbox_by_id.get(tid) or get_person_bbox(kpts, width, height, padding=20)
                track_color = color_for_track_id(tid)

                if args.show_skeleton:
                    frame = draw_skeleton(frame, kpts, width, height, track_color)
                if args.show_bbox:
                    frame = draw_bbox(frame, bbox, f"ID {tid} {LABEL_MAP.get(class_id, 'NORMAL')}", conf, class_id)

            if current_best_tid is not None and current_best_class != 0:
                cv2.rectangle(
                    frame,
                    (0, 0),
                    (width - 1, height - 1),
                    COLOR_MAP.get(current_best_class, COLOR_FALLING),
                    6,
                )

            processed_frames += 1
            process_idx += 1
            elapsed = time.time() - start_ts
            fps_now = processed_frames / max(elapsed, 1e-6)
            frame = draw_fps(frame, fps_now)

            if current_best_tid is not None:
                label = LABEL_MAP.get(current_best_class, "NORMAL")
                conf = conf_by_id[current_best_tid]
                cv2.putText(
                    frame,
                    f"BEST: ID {current_best_tid} {label} {conf * 100:.1f}%",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    COLOR_MAP.get(current_best_class, COLOR_NORMAL),
                    2,
                )

            if (
                local_alert_event is not None
                and float(local_alert_event.get("expires_at", 0.0)) > time.time()
            ):
                banner_text = (
                    f"ALERT: ID {local_alert_event['track_id']} "
                    f"{LABEL_MAP.get(int(local_alert_event['class_id']), local_alert_event['class_id'])} "
                    f"{float(local_alert_event['confidence']) * 100:.1f}%"
                )
                cv2.rectangle(frame, (0, 0), (width - 1, 54), (0, 0, 180), -1)
                cv2.putText(
                    frame,
                    banner_text,
                    (16, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )

            if writer is not None:
                writer.write(frame)

            if broadcaster is not None:
                stream_frame = frame
                if args.http_width and args.http_width > 0:
                    h, w = frame.shape[:2]
                    stream_height = int(args.http_width * h / w)
                    stream_frame = cv2.resize(frame, (args.http_width, stream_height))
                broadcaster.publish(stream_frame, jpeg_quality=args.http_jpeg_quality)

            if display_enabled:
                display_frame = frame
                if args.display_width and args.display_width > 0:
                    h, w = frame.shape[:2]
                    display_height = int(args.display_width * h / w)
                    display_frame = cv2.resize(frame, (args.display_width, display_height))
                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if time.time() - last_status_ts >= 2.0:
                active_tracks = len(last_kpts_by_id)
                status = LABEL_MAP.get(current_best_class, "NORMAL") if current_best_tid is not None else "NO_TRACK"
                banner_status = "none"
                if (
                    local_alert_event is not None
                    and float(local_alert_event.get("expires_at", 0.0)) > time.time()
                ):
                    banner_status = LABEL_MAP.get(
                        int(local_alert_event.get("class_id", 0)),
                        str(local_alert_event.get("class_id", "unknown")),
                    )
                print(
                    f"[live] fps={fps_now:.1f} active_tracks={active_tracks} "
                    f"status={status} alert_banner={banner_status}"
                )
                last_status_ts = time.time()

            frame_idx += 1

    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if broadcaster is not None:
            broadcaster.stop()
        if display_enabled:
            cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(description="Run live RTSP/webcam fall detection.")
    parser.set_defaults(prefer_trt=False)
    parser.add_argument("--source", type=str, required=True, help="RTSP URL, video path, or camera index like 0")
    parser.add_argument("--device", type=str, choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", type=str, choices=("auto", "gstreamer", "ffmpeg", "opencv"), default="gstreamer")
    parser.add_argument("--pose-model", type=str, default=None, help="Path to YOLO pose .pt or .engine")
    parser.add_argument("--weights", type=str, default=None, help="Path to ST-GCN .pt or .engine")
    parser.add_argument("--out", type=str, default=None, help="Optional annotated output video path")
    parser.add_argument("--display", action="store_true", help="Show a live OpenCV preview window")
    parser.add_argument("--display-width", type=int, default=960, help="Resize preview width when --display is enabled")
    parser.add_argument("--http-host", type=str, default="0.0.0.0", help="Host for MJPEG HTTP stream")
    parser.add_argument("--http-port", type=int, default=8080, help="Port for MJPEG HTTP stream; set 0 to disable")
    parser.add_argument("--http-width", type=int, default=960, help="Resize width for MJPEG HTTP stream")
    parser.add_argument("--http-jpeg-quality", type=int, default=80, help="JPEG quality for MJPEG HTTP stream")
    parser.add_argument("--process-fps", type=float, default=8.0, help="Max processed FPS")
    parser.add_argument("--pose-stride", type=int, default=1, help="Run pose every N processed frames")
    parser.add_argument("--step", type=int, default=1, help="Run ST-GCN every N pose updates per track")
    parser.add_argument("--window-frames", type=int, default=MAX_FRAMES, help="Sliding window length for ST-GCN")
    parser.add_argument("--vote-windows", type=int, default=3, help="Number of overlapping windows to aggregate by majority vote")
    parser.add_argument("--min-sequence-frames", type=int, default=MAX_FRAMES, help="Min buffered frames before classification; values smaller than --window-frames are ignored")
    parser.add_argument("--pose-imgsz", type=int, default=640, help="YOLO pose inference size (default: 640)")
    parser.add_argument("--pose-conf", type=float, default=0.5, help="Pose bbox confidence threshold")
    parser.add_argument("--kpt-conf", type=float, default=0.3, help="Pose keypoint confidence threshold")
    parser.add_argument("--cls-threshold", type=float, default=0.5, help="Fall detector threshold")
    parser.add_argument("--max-persons", type=int, default=5, help="Keep at most N tracks for downstream processing; use 0 to keep all")
    parser.add_argument("--min-stgcn-joints", type=int, default=5, help="Require at least N visible joints before feeding a pose frame into ST-GCN; default skips only very-poor poses (0-4 joints)")
    parser.add_argument("--rtsp-latency-ms", type=int, default=80, help="RTSP latency for GStreamer")
    parser.add_argument("--min-fall", type=int, default=1, help="AlertManager min FALLING frames")
    parser.add_argument("--min-lying", type=int, default=2, help="AlertManager min LYING frames")
    parser.add_argument("--enable-smoothing", action="store_true", help="Apply post-ST-GCN temporal smoothing to labels")
    parser.add_argument("--fall-hold-frames", type=int, default=3, help="Hold FALLING for N classifier updates before allowing LYING")
    parser.add_argument("--fall-enter-count", type=int, default=1, help="Require N consecutive FALLING predictions to enter FALLING")
    parser.add_argument("--lying-enter-count", type=int, default=2, help="Require N consecutive LYING predictions to enter LYING")
    parser.add_argument("--normal-enter-count", type=int, default=2, help="Require N consecutive NORMAL predictions to return to NORMAL")
    parser.add_argument("--prefer-trt", dest="prefer_trt", action="store_true", help="Use TensorRT models instead of the default .pt priority")
    parser.add_argument("--disable-trt", action="store_true", help="Deprecated: .pt models are now preferred by default")
    parser.add_argument("--enable-alerts", action="store_true", help="Enable Telegram alerts via alert_manager.py")
    parser.add_argument("--disable-local-alert", action="store_true", help="Disable local machine alert banner, bell, and evidence snapshots")
    parser.add_argument("--local-alert-dir", type=str, default=str(BASE_DIR / "alerts"), help="Directory for local alert evidence snapshots")
    parser.add_argument("--local-alert-banner-sec", type=float, default=3.0, help="How long to show the local alert banner")
    parser.add_argument("--debug-probs", action="store_true", help="Print per-track ST-GCN probabilities and selected window")
    parser.add_argument("--hide-skeleton", action="store_true", help="Disable skeleton overlay")
    parser.add_argument("--hide-bbox", action="store_true", help="Disable bbox overlay")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.disable_trt:
        args.prefer_trt = False
    args.enable_local_alert = not args.disable_local_alert
    args.show_skeleton = not args.hide_skeleton
    args.show_bbox = not args.hide_bbox
    run_live(args)


if __name__ == "__main__":
    main()
