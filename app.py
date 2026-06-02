import streamlit as st
import cv2
import numpy as np
import torch
import time
from collections import deque, defaultdict
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent))
from pose import DEFAULT_POSE_MODEL_SIZE, DEFAULT_TRACKER, PoseEstimator, PoseEstimatorConfig, SKELETON_PAIRS
from gcn import MAX_FRAMES
from infer import FallDetector, majority_vote_history_frames
from alert_manager import AlertManager

BASE_DIR = Path(__file__).resolve().parent

import threading

class ThreadedCamera:
    def __init__(self, source, backend):
        self.capture = cv2.VideoCapture(source, backend)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.status = False
        self.frame = None
        self.stopped = False
        
        if self.capture.isOpened():
            self.status, self.frame = self.capture.read()
            # Bắt đầu một luồng ngầm liên tục hút frame để chống tràn buffer
            self.thread = threading.Thread(target=self.update, args=(), daemon=True)
            self.thread.start()

    def update(self):
        while not self.stopped:
            if self.capture.isOpened():
                self.capture.grab() # Chỉ lấy frame mới nhất, bỏ qua frame cũ
                self.status, self.frame = self.capture.retrieve()
            time.sleep(0.01) # Nghỉ 10ms để không ăn hết 100% CPU

    def read(self):
        return self.status, self.frame

    def isOpened(self):
        return self.capture.isOpened()
        
    def get(self, propId):
        return self.capture.get(propId)

    def release(self):
        self.stopped = True
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join()
        self.capture.release()  
        
def safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except OSError:
        pass

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fall Detection System",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;600;700&display=swap');

/* Reset & Base */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0a0a0f; color: #e2e8f0; }

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f0f1a;
    border-right: 1px solid #1e2030;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* Main title */
.hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 600;
    color: #f8fafc;
    letter-spacing: -0.02em;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 0.85rem;
    color: #64748b;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

/* Status cards */
.status-card {
    background: #0f0f1a;
    border: 1px solid #1e2030;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
}
.status-normal  { border-left: 3px solid #22c55e; }
.status-falling { border-left: 3px solid #ef4444; }
.status-lying   { border-left: 3px solid #f97316; }
.status-alert   { border-left: 3px solid #ef4444; background: #1a0f0f; animation: pulse 1s infinite; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
}

.status-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.2rem;
}
.status-conf {
    font-size: 0.8rem;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
}
.label-normal  { color: #22c55e; }
.label-falling { color: #ef4444; }
.label-lying   { color: #f97316; }

/* Metric cards */
.metric-row { display: flex; gap: 0.6rem; margin-bottom: 1rem; }
.metric-card {
    flex: 1;
    background: #0f0f1a;
    border: 1px solid #1e2030;
    border-radius: 8px;
    padding: 0.8rem;
    text-align: center;
}
.metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 600;
    color: #f8fafc;
}
.metric-lbl { font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }

/* Timeline log */
.log-container {
    background: #0a0a0f;
    border: 1px solid #1e2030;
    border-radius: 8px;
    padding: 0.8rem;
    max-height: 180px;
    overflow-y: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
}
.log-item { padding: 0.2rem 0; border-bottom: 1px solid #0f0f1a; display: flex; gap: 0.8rem; }
.log-time { color: #475569; }
.log-normal  { color: #22c55e; }
.log-falling { color: #ef4444; }
.log-lying   { color: #f97316; }
.log-alert   { color: #ef4444; font-weight: 600; }

/* Divider */
.section-divider {
    border: none;
    border-top: 1px solid #1e2030;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# ── Colors ────────────────────────────────────────────────────────────────────
COLOR_NORMAL  = (0, 200, 0)
COLOR_FALLING = (0, 0, 255)
COLOR_LYING   = (0, 165, 255)
COLOR_JOINT   = (255, 220, 50)
COLOR_MAP     = {0: COLOR_NORMAL, 1: COLOR_FALLING, 2: COLOR_LYING}
LABEL_MAP     = {0: "NORMAL", 1: "FALLING", 2: "LYING"}
CSS_CLASS_MAP = {0: "normal", 1: "falling", 2: "lying"}

# ── Runtime tuning (stability-first) ─────────────────────────────────────────
TARGET_PROCESS_FPS = 7
SEQUENCE_SAMPLE_STRIDE = 5      # lấy frame index 0,5,10,15,...
# Dự đoán thưa hơn để giảm giật khi chạy live
PREDICT_EVERY_POSE_UPDATES = 2
DEFAULT_POSE_IMGSZ = 416
DEFAULT_DISPLAY_WIDTH = 640
DEFAULT_RTSP_LATENCY_MS = 80
DEFAULT_CAMERA_BACKEND = "gstreamer"
DEFAULT_PREFER_TRT = True

# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_skeleton(frame, kpts_norm, width, height, color):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    for p1_idx, p2_idx in SKELETON_PAIRS:
        p1, p2 = kpts_px[p1_idx], kpts_px[p2_idx]
        if p1[2] == 0 or p2[2] == 0: continue
        if (int(p1[0]) == 0 and int(p1[1]) == 0) or (int(p2[0]) == 0 and int(p2[1]) == 0): continue
        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness=2)
    for kpt in kpts_px:
        if kpt[2] == 0 or (int(kpt[0]) == 0 and int(kpt[1]) == 0): continue
        cv2.circle(frame, (int(kpt[0]), int(kpt[1])), 4, COLOR_JOINT, -1)
    return frame

def get_person_bbox(kpts_norm, width, height, padding=15):
    kpts_px = kpts_norm.copy()
    kpts_px[:, 0] *= width
    kpts_px[:, 1] *= height
    valid = kpts_px[kpts_px[:, 2] > 0]
    if len(valid) < 3: return None
    valid = valid[(valid[:, 0] > 1) & (valid[:, 1] > 1)]
    if len(valid) < 3: return None
    xs, ys = valid[:, 0], valid[:, 1]
    def iqr_clip(a):
        q1, q3 = np.percentile(a, 25), np.percentile(a, 75)
        iqr = q3 - q1
        return a[(a >= q1 - 1.5*iqr) & (a <= q3 + 1.5*iqr)]
    xs_f, ys_f = iqr_clip(xs), iqr_clip(ys)
    if len(xs_f) == 0 or len(ys_f) == 0: return None
    x1 = max(0, int(xs_f.min()) - padding)
    y1 = max(0, int(ys_f.min()) - padding)
    x2 = min(width-1,  int(xs_f.max()) + padding)
    y2 = min(height-1, int(ys_f.max()) + padding)
    if (x2-x1) < 20 or (y2-y1) < 20: return None
    return (x1, y1, x2, y2)

def draw_bbox(frame, bbox, label, confidence, class_id):
    if bbox is None: return frame
    x1, y1, x2, y2 = bbox
    color = COLOR_MAP.get(class_id, COLOR_NORMAL)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = f"{label}  {confidence*100:.1f}%"
    # font lớn hơn một chút để ID dễ nhìn trên Jetson/NX
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
    (tw, tht), bl = cv2.getTextSize(tag, font, fs, th)
    pad = 5
    tag_h = tht + bl + pad*2
    ty1 = y1 - tag_h if y1 >= tag_h else y1
    ty2 = ty1 + tag_h
    tx2 = min(x1 + tw + pad*2, frame.shape[1]-1)
    cv2.rectangle(frame, (x1, ty1), (tx2, ty2), color, -1)
    cv2.putText(frame, tag, (x1+pad, ty2-bl-pad), font, fs, (255,255,255), th, cv2.LINE_AA)
    return frame

def color_for_track_id(tid: int):
    # deterministic color by id
    palette = [
        (0, 200, 0), (0, 0, 255), (0, 165, 255), (255, 0, 255), (255, 255, 0),
        (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 255),
    ]
    return palette[int(tid) % len(palette)]

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models(device: str, pose_imgsz: int, prefer_trt: bool):
    trt_available = False
    if prefer_trt and device == "cuda":
        try:
            import tensorrt as trt  # noqa: F401
            trt_available = True
        except Exception as e:
            safe_print(f"[App] TensorRT unavailable, fallback to PyTorch: {e}")
            trt_available = False

    engine_path = BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.engine"
    pt_path     = BASE_DIR / "checkpoints" / "le2i_v1_2_newstgcn" / "best.pt"

    estimator = None
    estimator_errors = []
    estimator_modes = [True, False] if prefer_trt and trt_available and device == "cuda" else [False]
    for use_tensorrt in estimator_modes:
        try:
            estimator = PoseEstimator(PoseEstimatorConfig(
                model_size="m",
                device=device,
                conf_threshold=0.5,
                kpt_conf_threshold=0.3,
                max_persons=5,
                target_fps=None,
                imgsz=pose_imgsz,
                use_tensorrt=use_tensorrt,
                enable_tracking=True,
                tracker=DEFAULT_TRACKER,
                persist_tracks=True,
            ))
            safe_print(
                f"[App] PoseEstimator loaded ({'TensorRT' if use_tensorrt else 'PyTorch'})"
                f" size={estimator.cfg.model_size} model={getattr(estimator, 'model_path', 'unknown')}"
            )
            break
        except Exception as e:
            estimator_errors.append(f"{'TensorRT' if use_tensorrt else 'PyTorch'}: {e}")

    if estimator is None:
        raise RuntimeError(
            "Không thể khởi tạo PoseEstimator. "
            + " | ".join(estimator_errors)
        )

    detector = None
    detector_errors = []
    detector_candidates = []
    if prefer_trt and trt_available and device == "cuda" and engine_path.exists():
        detector_candidates.append(engine_path)
    if pt_path.exists():
        detector_candidates.append(pt_path)
    detector_candidates.append(None)

    for weights in detector_candidates:
        try:
            detector = FallDetector(
                weights_path=str(weights) if weights is not None else None,
                device=device,
                threshold=0.5,
                max_frames=MAX_FRAMES,
            )
            if weights is None:
                safe_print("[App] FallDetector dùng random weights (test only)")
            else:
                safe_print(f"[App] FallDetector loaded: {weights.name}")
            break
        except Exception as e:
            label = weights.name if weights is not None else "random"
            detector_errors.append(f"{label}: {e}")

    if detector is None:
        raise RuntimeError(
            "Không thể khởi tạo FallDetector. "
            + " | ".join(detector_errors)
        )

    return estimator, detector


def build_gstreamer_pipeline(rtsp_url: str, latency_ms: int) -> str:
    return (
        f"rtspsrc location={rtsp_url} protocols=tcp latency={latency_ms} drop-on-latency=true ! "
        "rtph264depay ! h264parse ! nvv4l2decoder ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def open_camera(rtsp_url: str, latency_ms: int, preferred_backend: str):
    backend_map = {
        "ffmpeg": [("ffmpeg", rtsp_url, cv2.CAP_FFMPEG), ("opencv", rtsp_url, cv2.CAP_ANY)],
        "opencv": [("opencv", rtsp_url, cv2.CAP_ANY), ("ffmpeg", rtsp_url, cv2.CAP_FFMPEG)],
        "gstreamer": [
            ("gstreamer", build_gstreamer_pipeline(rtsp_url, latency_ms), cv2.CAP_GSTREAMER),
            ("ffmpeg", rtsp_url, cv2.CAP_FFMPEG),
            ("opencv", rtsp_url, cv2.CAP_ANY),
        ],
    }
    attempts = backend_map.get(preferred_backend, backend_map["ffmpeg"])

    last_cap = None
    for backend_name, source, backend in attempts:
        # THAY ĐỔI Ở ĐÂY: Sử dụng ThreadedCamera thay vì cv2.VideoCapture
        cap = ThreadedCamera(source, backend)
        
        if cap.isOpened():
            return cap, backend_name

        last_cap = cap
        cap.release()

    return last_cap, "failed"


def read_latest_frame(cap, skip_grabs: int = 2):
    """
    Đọc frame mới nhất từ stream, bỏ qua vài frame cũ trong buffer
    để giảm hiện tượng đứng hình/lag do backlog RTSP.
    """
    if cap is None or not cap.isOpened():
        return False, None

    for _ in range(max(0, skip_grabs)):
        if not cap.grab():
            break
    ret, frame = cap.retrieve()
    if not ret:
        ret, frame = cap.read()
    return ret, frame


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


def process_uploaded_video(
    uploaded_video,
    estimator,
    detector,
    pose_stride: int,
    step_frames: int,
    show_skeleton: bool,
    show_bbox: bool,
    min_fall: int,
    min_lying: int,
):
    suffix = Path(uploaded_video.name).suffix or ".mp4"
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_in.write(uploaded_video.getbuffer())
    tmp_in.flush()
    tmp_in.close()

    cap = cv2.VideoCapture(tmp_in.name)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở video upload.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_out.close()

    writer = None
    output_codec = None
    for codec in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(
            tmp_out.name,
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if writer.isOpened():
            output_codec = codec
            break
        writer.release()
        writer = None

    if writer is None:
        raise RuntimeError("Không thể tạo video output cho uploaded video.")

    progress = st.progress(0.0, text="Processing uploaded video...")

    vote_windows = 3
    history_frames = majority_vote_history_frames(detector.max_frames, step_frames, vote_windows)
    kpt_buffer = deque(maxlen=history_frames)
    last_kpts = None
    cur_class = 0
    cur_conf = 1.0
    pose_tick = 0
    frame_idx = 0
    last_frame_rgb = None

    stats = {"normal": 0, "falling": 0, "lying": 0, "alerts": 0}
    logs = []
    alert_state = {
        "min_fall": min_fall,
        "min_lying": min_lying,
        "fall_count": 0,
        "lying_count": 0,
        "has_fallen": False,
        "is_alerted": False,
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            should_run_pose = (frame_idx % pose_stride == 0)
            if should_run_pose:
                last_kpts = estimator._infer_frame(frame, width, height)
                kpt_buffer.append(last_kpts)
                pose_tick += 1

                if pose_tick % step_frames == 0 and len(kpt_buffer) >= detector.max_frames:
                    buf = np.stack(list(kpt_buffer), axis=0)
                    result = detector.predict_majority_vote(
                        buf,
                        window_size=detector.max_frames,
                        step=step_frames,
                        max_windows=vote_windows,
                    )
                    new_class = result["predicted_class"]
                    cur_conf = result["confidence"]

                    if new_class != cur_class:
                        logs.append({
                            "time": f"frame {frame_idx}",
                            "msg": f"→ {LABEL_MAP[new_class]} ({cur_conf*100:.1f}%)",
                            "css": CSS_CLASS_MAP[new_class],
                        })

                    cur_class = new_class
                    stats[LABEL_MAP[cur_class].lower()] += 1

                    if update_local_alert_state(alert_state, cur_class):
                        stats["alerts"] += 1
                        logs.append({
                            "time": f"frame {frame_idx}",
                            "msg": "🚨 ALERT DETECTED",
                            "css": "alert",
                        })

            kpts = last_kpts if last_kpts is not None else np.zeros((17, 3), dtype=np.float32)
            color = COLOR_MAP.get(cur_class, COLOR_NORMAL)

            if show_skeleton:
                frame = draw_skeleton(frame, kpts, width, height, color)
            if show_bbox:
                bbox = get_person_bbox(kpts, width, height)
                frame = draw_bbox(frame, bbox, LABEL_MAP[cur_class], cur_conf, cur_class)
            if cur_class != 0:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, 5)

            writer.write(frame)
            last_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_idx += 1

            if total_frames > 0 and frame_idx % 5 == 0:
                progress.progress(min(frame_idx / total_frames, 1.0), text=f"Processing uploaded video... {frame_idx}/{total_frames}")
    finally:
        cap.release()
        writer.release()
        progress.empty()

    video_bytes = None
    try:
        with open(tmp_out.name, "rb") as f:
            video_bytes = f.read()
    except Exception:
        video_bytes = None

    return {
        "output_path": tmp_out.name,
        "output_codec": output_codec,
        "video_bytes": video_bytes,
        "last_frame_rgb": last_frame_rgb,
        "stats": stats,
        "logs": logs[-20:],
        "last_class": cur_class,
        "last_conf": cur_conf,
    }

# ── Session state ─────────────────────────────────────────────────────────────
if "log" not in st.session_state:
    st.session_state.log = []
if "stats" not in st.session_state:
    st.session_state.stats = {"normal": 0, "falling": 0, "lying": 0, "alerts": 0}
if "uploaded_result" not in st.session_state:
    st.session_state.uploaded_result = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1rem 0 0.5rem'>
        <div style='font-family:JetBrains Mono,monospace;font-size:1rem;font-weight:600;color:#f8fafc'>
            ⚡ FALL DETECTION
        </div>
        <div style='font-size:0.75rem;color:#475569;margin-top:0.2rem'>
            Live Camera Stream
        </div>
    </div>
    <hr style='border-color:#1e2030;margin:0.8rem 0'>
    """, unsafe_allow_html=True)

    st.markdown("**Camera Setup**")
    rtsp_url = st.text_input("RTSP/IP Camera Link", value="rtsp://asilla:Asilla2024@192.168.2.174:554/1")
    uploaded_video = st.file_uploader(
        "Input Video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Chọn video local để preview hoặc dùng cho bước xử lý tiếp theo.",
    )
    process_uploaded = st.button(
        "▶ Process Uploaded Video",
        use_container_width=True,
        disabled=uploaded_video is None,
    )
    
    # Nút bật tắt Camera trực tiếp
    run_live = st.toggle("🔴 Bật/Tắt Camera Live", value=False)

    st.markdown("<hr style='border-color:#1e2030;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("")
    st.caption(
        f"Realtime ~{TARGET_PROCESS_FPS} FPS | Sample pose mỗi {SEQUENCE_SAMPLE_STRIDE} frame "
        "(0,5,10,15,...)"
    )
    pose_stride = SEQUENCE_SAMPLE_STRIDE
    step_frames = PREDICT_EVERY_POSE_UPDATES
    max_process_fps = TARGET_PROCESS_FPS
    pose_imgsz = DEFAULT_POSE_IMGSZ
    rtsp_latency_ms = DEFAULT_RTSP_LATENCY_MS
    camera_backend = DEFAULT_CAMERA_BACKEND
    prefer_trt = DEFAULT_PREFER_TRT

    st.markdown("**Hiển thị**")
    show_skeleton = st.toggle("Hiện skeleton", value=True)
    show_bbox = st.toggle("Hiện bounding box", value=True)
    display_width = st.slider("Độ rộng khung hình", 480, 960, DEFAULT_DISPLAY_WIDTH, step=80)

    st.markdown("<hr style='border-color:#1e2030;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("**Alert Config**")
    min_fall = st.number_input("Min FALLING detections", 1, 5, 1)
    min_lying = st.number_input("Min LYING detections", 1, 5, 2)

    if st.button("🗑 Reset Stats", use_container_width=True):
        st.session_state.log   = []
        st.session_state.stats = {"normal": 0, "falling": 0, "lying": 0, "alerts": 0}
        st.rerun()

# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-title'>🚨 Fall Detection System</div>
<div class='hero-sub'>Real-time · YOLOv8-Pose · ST-GCN · Telegram Alert</div>
""", unsafe_allow_html=True)

col_video, col_panel = st.columns([3, 1])

with col_video:
    video_placeholder = st.empty()
    if not run_live:
        if uploaded_video is not None:
            video_placeholder.video(uploaded_video)
        else:
            video_placeholder.markdown("""
            <div style='background:#0f0f1a;border:1px dashed #1e2030;border-radius:12px;
                        height:420px;display:flex;align-items:center;justify-content:center;
                        flex-direction:column;gap:0.5rem'>
                <div style='font-size:2rem'>🎥</div>
                <div style='color:#475569;font-size:0.9rem'>Chọn Input Video hoặc bật Camera Live để bắt đầu</div>
            </div>
            """, unsafe_allow_html=True)

with col_panel:
    st.markdown("**Live Status**")
    status_placeholder = st.empty()
    status_placeholder.markdown("""
    <div class='status-card status-normal'>
        <div class='status-label label-normal'>● NORMAL</div>
        <div class='status-conf'>Waiting for camera...</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("**Session Stats**")
    metrics_placeholder = st.empty()
    
    def update_metrics_ui():
        s = st.session_state.stats
        metrics_placeholder.markdown(f"""
        <div class='metric-row'>
            <div class='metric-card'>
                <div class='metric-val' style='color:#22c55e'>{s['normal']}</div>
                <div class='metric-lbl'>Normal</div>
            </div>
            <div class='metric-card'>
                <div class='metric-val' style='color:#ef4444'>{s['falling']}</div>
                <div class='metric-lbl'>Fall</div>
            </div>
        </div>
        <div class='metric-row'>
            <div class='metric-card'>
                <div class='metric-val' style='color:#f97316'>{s['lying']}</div>
                <div class='metric-lbl'>Lying</div>
            </div>
            <div class='metric-card'>
                <div class='metric-val' style='color:#ef4444'>{s['alerts']}</div>
                <div class='metric-lbl'>Alerts</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    update_metrics_ui()

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("**Event Log**")
    log_placeholder = st.empty()

def render_log():
    logs = st.session_state.log[-20:][::-1]
    items = ""
    for entry in logs:
        css = entry["css"]
        items += f"""<div class='log-item'>
            <span class='log-time'>{entry['time']}</span>
            <span class='log-{css}'>{entry['msg']}</span>
        </div>"""
        
    empty_msg = "<span style='color:#475569'>No events yet</span>"
    
    log_placeholder.markdown(
        f"<div class='log-container'>{items if items else empty_msg}</div>",
        unsafe_allow_html=True
    )

render_log()

def add_log(msg, css="normal"):
    t = time.strftime("%H:%M:%S")
    st.session_state.log.append({"time": t, "msg": msg, "css": css})


if uploaded_video is not None and not run_live and process_uploaded:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with st.spinner(f"Running uploaded video on {device}..."):
        estimator, detector = load_models(device, pose_imgsz, prefer_trt)
        result = process_uploaded_video(
            uploaded_video=uploaded_video,
            estimator=estimator,
            detector=detector,
            pose_stride=pose_stride,
            step_frames=step_frames,
            show_skeleton=show_skeleton,
            show_bbox=show_bbox,
            min_fall=min_fall,
            min_lying=min_lying,
        )
    st.session_state.uploaded_result = result
    st.session_state.stats = result["stats"]
    st.session_state.log = result["logs"]

if uploaded_video is None and not run_live:
    st.session_state.uploaded_result = None

if uploaded_video is not None and not run_live and st.session_state.uploaded_result is not None:
    result = st.session_state.uploaded_result
    if result.get("video_bytes"):
        video_placeholder.video(result["video_bytes"])
    elif result.get("last_frame_rgb") is not None:
        video_placeholder.image(result["last_frame_rgb"], channels="RGB", use_container_width=True)
        st.warning("Video output đã xử lý xong nhưng không phát được trong trình duyệt. Kiểm tra codec output hoặc tải file để xem.")
    else:
        st.warning("Đã xử lý video nhưng không tạo được preview output.")

    last_class = result["last_class"]
    last_conf = result["last_conf"]
    css = CSS_CLASS_MAP.get(last_class, "normal")
    lbl = LABEL_MAP.get(last_class, "NORMAL")
    status_placeholder.markdown(f"""
    <div class='status-card status-{css}'>
        <div class='status-label label-{css}'>● {lbl}</div>
        <div class='status-conf'>conf: {last_conf*100:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

    update_metrics_ui()
    render_log()
    st.caption(f"Processed output codec: {result.get('output_codec', 'unknown')}")

# ── Process Live Camera ───────────────────────────────────────────────────────
if run_live:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with st.spinner(f"Loading models on {device}..."):
        estimator, detector = load_models(device, pose_imgsz, prefer_trt)
    alert_mgrs = {}

    cap = None
    try:
        cap, cap_backend = open_camera(rtsp_url, rtsp_latency_ms, camera_backend)
        if not cap or not cap.isOpened():
            st.error(f"❌ Không thể kết nối tới Camera: {rtsp_url}")
            st.stop()

        ret, frame = cap.read()
        if not ret:
            st.error("❌ Camera chưa trả frame. Vui lòng kiểm tra lại kết nối RTSP/LAN.")
            st.stop()

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        vote_windows = 3
        history_frames = majority_vote_history_frames(detector.max_frames, step_frames, vote_windows)
        kpt_buffers = defaultdict(lambda: deque(maxlen=history_frames))  # tid -> deque([17,3])
        last_kpts_by_id = {}
        last_bbox_by_id = {}
        pose_ticks = defaultdict(int)  # tid -> pose updates count
        track_last_seen = {}
        class_by_id = defaultdict(int)
        conf_by_id = defaultdict(lambda: 1.0)
        frame_idx   = 0
        last_process_ts = 0.0
        render_every = 4
        read_failures = 0
        pose_cycle_idx = 0

        add_log(f"Đã kết nối Camera IP bằng {cap_backend}", "normal")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                read_failures += 1
                if read_failures >= 30:
                    add_log("Mất frame từ camera, đang kết nối lại...", "alert")
                    cap.release()
                    cap, cap_backend = open_camera(rtsp_url, rtsp_latency_ms, camera_backend)
                    read_failures = 0
                    if not cap or not cap.isOpened():
                        st.error("❌ Camera mất kết nối và không thể tự kết nối lại.")
                        st.stop()
                time.sleep(0.05)
                continue
            read_failures = 0

            now = time.perf_counter()
            if now - last_process_ts < (1.0 / max(max_process_fps, 1)):
                frame_idx += 1
                continue
            last_process_ts = now

            should_run_pose = (frame_idx % pose_stride == 0)
            if should_run_pose:
                pose_cycle_idx += 1
                tracks = estimator.infer_tracks(frame, width, height)
                safe_print(f"[Live] tracks this frame: {len(tracks)}")
                # cập nhật per-track buffers
                for tr in tracks:
                    tid = int(tr["id"])
                    kpts = tr["kpts"]
                    last_kpts_by_id[tid] = kpts
                    last_bbox_by_id[tid] = tr.get("bbox")
                    kpt_buffers[tid].append(kpts)
                    pose_ticks[tid] += 1
                    track_last_seen[tid] = pose_cycle_idx

                    if tid not in alert_mgrs:
                        alert_mgrs[tid] = AlertManager(min_fall_frames=min_fall, min_lying_frames=min_lying)

                    if pose_ticks[tid] % step_frames == 0 and len(kpt_buffers[tid]) >= detector.max_frames:
                        buf = np.stack(list(kpt_buffers[tid]), axis=0)
                        result = detector.predict_majority_vote(
                            buf,
                            window_size=detector.max_frames,
                            step=step_frames,
                            max_windows=vote_windows,
                        )
                        new_class = int(result["predicted_class"])
                        new_conf = float(result["confidence"])

                        if new_class != class_by_id[tid]:
                            lbl = LABEL_MAP[new_class]
                            css = CSS_CLASS_MAP[new_class]
                            add_log(f"[ID {tid}] → {lbl} ({new_conf*100:.1f}%)", css)

                        class_by_id[tid] = new_class
                        conf_by_id[tid] = new_conf
                        st.session_state.stats[LABEL_MAP[new_class].lower()] += 1

                        triggered = alert_mgrs[tid].update(class_id=new_class, frame=frame.copy())
                        if triggered:
                            st.session_state.stats["alerts"] += 1
                            add_log(f"[ID {tid}] 🚨 ALERT SENT TO TELEGRAM", "alert")

                stale_ids = [
                    tid
                    for tid, last_seen in list(track_last_seen.items())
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
                    alert_mgrs.pop(tid, None)

                # update status: chọn class "nguy hiểm nhất" trong frame
                if tracks:
                    # priority: FALLING(1) > LYING(2) > NORMAL(0)
                    priority = {1: 2, 2: 1, 0: 0}
                    best_tid = None
                    best_cls = 0
                    best_score = -1
                    for tr in tracks:
                        tid = int(tr["id"])
                        cls = int(class_by_id[tid])
                        score = priority.get(cls, 0)
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                            best_cls = cls

                    lbl = LABEL_MAP[best_cls]
                    css = CSS_CLASS_MAP[best_cls]
                    status_placeholder.markdown(f"""
                    <div class='status-card status-{css}'>
                        <div class='status-label label-{css}'>● {lbl}  <span style='color:#475569;font-size:0.8rem'>ID {best_tid} · {len(tracks)} tracks</span></div>
                        <div class='status-conf'>conf: {conf_by_id[best_tid]*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    update_metrics_ui()
                    render_log()

            # draw all known tracks (latest)
            for tid, kpts in list(last_kpts_by_id.items()):
                cls = int(class_by_id[tid])
                confv = float(conf_by_id[tid])
                color = color_for_track_id(tid)
                if show_skeleton:
                    frame = draw_skeleton(frame, kpts, width, height, color)
                if show_bbox:
                    bbox = last_bbox_by_id.get(tid) or get_person_bbox(kpts, width, height)
                    frame = draw_bbox(frame, bbox, f"ID {tid} {LABEL_MAP[cls]}", confv, cls)

            # UI render thưa hơn để giảm tải Streamlit
            if frame_idx % render_every == 0:
                h, w = frame.shape[:2]
                frame_small = cv2.resize(frame, (display_width, int(display_width * h / w)))
                frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            frame_idx += 1
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

# streamlit run app.py &
# ssh -p 443 -R80:localhost:8501 a.pinggy.io
