import argparse
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Union
from http import server # Thư viện để làm Web Server
import queue
import cv2
import grpc
from alert_manager import AlertManager

SLIDE_STEP = 5
# ---------------------------------------------------------
# Thiết lập đường dẫn import
# ---------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
POSE_DIR = ROOT_DIR / "pose"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(POSE_DIR) not in sys.path:
    sys.path.insert(0, str(POSE_DIR))

import pose.pose_pb2 as pb2
import pose.pose_pb2_grpc as pb2_grpc
import protos.stgcn_pb2 as stgcn_pb2
import protos.stgcn_pb2_grpc as stgcn_pb2_grpc

MAX_FRAMES = 30 # T=30 frames cho ST-GCN

# =====================================================================
# CLASS PHÁT LIVESTREAM LÊN TRÌNH DUYỆT (TỪ BẢN CŨ CỦA BẠN)
# =====================================================================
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
  <title>Live Fall Detection - Edge Client</title>
  <style>
    body {{ margin: 0; background: #0b0f14; color: #e5e7eb; font-family: sans-serif; }}
    .wrap {{ padding: 12px; }}
    .title {{ font-size: 24px; margin-bottom: 10px; font-weight: bold; }}
    img {{ width: 100%; max-width: 1280px; height: auto; border: 2px solid #1f2937; border-radius: 8px; }}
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
                pass # Tắt log HTTP thừa thải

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

# =====================================================================

class ThreadedCamera:
    def __init__(self, source: Union[str, int]):
        self.source = source
        self.capture = cv2.VideoCapture(source)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.status = False
        self.frame = None
        self.stopped = False
        self.thread = None

        if self.capture.isOpened():
            self.status, self.frame = self.capture.read()
            self.thread = threading.Thread(target=self.update, daemon=True)
            self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.capture.isOpened():
                self.status = False
                time.sleep(0.05)
                continue
            self.capture.grab()
            self.status, self.frame = self.capture.retrieve()
            time.sleep(0.01)

    def read(self):
        return self.status, self.frame

    def is_opened(self) -> bool:
        return self.capture.isOpened()

    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.capture.release()

@dataclass
class CameraStreamConfig:
    cam_id: str
    source: Union[str, int]
    pose_target: str = "localhost:50051"
    stgcn_target: str = "localhost:50052"  
    http_port: int = 8080 # Cổng Web Server
    target_send_fps: float = 14.0
    jpeg_quality: int = 80
    startup_delay: float = 1.0
    reconnect_delay: float = 3.0

class CameraPoseWorker(threading.Thread):
    def __init__(self, config: CameraStreamConfig, stop_event: threading.Event):
        super().__init__(daemon=True, name=f"pose-client-{config.cam_id}")
        self.cfg = config
        self.stop_event = stop_event

    def _log(self, message: str):
        print(f"[{self.cfg.cam_id}] {message}")

    def _request_iterator(self, camera: ThreadedCamera, frame_queue: queue.Queue) -> Iterable[pb2.ImageRequest]:
        last_send_time = 0.0
        frame_delay = 1.0 / max(self.cfg.target_send_fps, 0.1)
        empty_reads = 0

        while not self.stop_event.is_set():
            now = time.time()
            if now - last_send_time < frame_delay:
                time.sleep(0.005)
                continue

            ret, frame = camera.read()
            if not ret or frame is None:
                empty_reads += 1
                if empty_reads >= 50:
                    raise RuntimeError("Camera stopped returning frames.")
                time.sleep(0.02)
                continue

            empty_reads = 0
            last_send_time = now

            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)])
            if not ok:
                continue

            # Cache frame gốc lại trước khi gửi đi
            try:
                frame_queue.put_nowait(frame.copy())
            except queue.Full:
                frame_queue.get_nowait()  # Bỏ frame cũ nhất nếu queue đầy
                frame_queue.put_nowait(frame.copy())

            yield pb2.ImageRequest(cam_id=self.cfg.cam_id, image_data=buffer.tobytes())

    def _stream_once(self):
        camera = ThreadedCamera(self.cfg.source)
        if not camera.is_opened():
            camera.stop()
            raise RuntimeError(f"Cannot open camera source: {self.cfg.source}")

        time.sleep(self.cfg.startup_delay)

        frame_queue = queue.Queue(maxsize=60)

        pose_channel = grpc.insecure_channel(self.cfg.pose_target)
        pose_stub = pb2_grpc.PoseServiceStub(pose_channel)

        stgcn_channel = grpc.insecure_channel(self.cfg.stgcn_target)
        stgcn_stub = stgcn_pb2_grpc.STGCNServiceStub(stgcn_channel)

        track_buffers = defaultdict(lambda: deque(maxlen=MAX_FRAMES))
        latest_actions = {}
        alert_managers = {}  # ← Thêm

        broadcaster = MjpegBroadcaster(host="0.0.0.0", port=self.cfg.http_port)
        broadcaster.start()
        self._log(f"Đã mở luồng xem trực tiếp! Truy cập: http://localhost:{self.cfg.http_port}/")

        try:
            responses = pose_stub.StreamPredict(self._request_iterator(camera, frame_queue))

            for response in responses:
                if self.stop_event.is_set():
                    break

                try:
                    display_frame = frame_queue.get(timeout=1.0)
                except queue.Empty:
                    self._log("Cảnh báo: Không lấy được frame từ queue, bỏ qua response này.")
                    continue

                display_frame = display_frame.copy()

                for pose in response.poses:
                    track_id = pose.track_id

                    valid_kpts = sum(1 for kpt in pose.keypoints if kpt.conf > 0.3)
                    if valid_kpts < 5:
                        continue

                    stgcn_kpts = [stgcn_pb2.Keypoint(x=k.x, y=k.y, conf=k.conf) for k in pose.keypoints]
                    pose_frame = stgcn_pb2.PoseFrame(
                        keypoints=stgcn_kpts,
                        timestamp_ms=int(time.time() * 1000)
                    )

                    track_buffers[track_id].append(pose_frame)

                    if track_id not in latest_actions:
                        latest_actions[track_id] = {"label": "WAITING...", "conf": 0.0}

                    # ← Tạo AlertManager cho track mới
                    if track_id not in alert_managers:
                        alert_managers[track_id] = AlertManager(min_fall_frames=1, min_lying_frames=2)

                    if len(track_buffers[track_id]) == MAX_FRAMES:
                        sequence = stgcn_pb2.TrackedPoseSequence(
                            cam_id=self.cfg.cam_id,
                            track_id=track_id,
                            frames=list(track_buffers[track_id])
                        )

                        try:
                            action_resp = stgcn_stub.ClassifySequence(sequence)
                            label = action_resp.scores[0].label if action_resp.scores else "UNKNOWN"
                            latest_actions[track_id] = {"label": label, "conf": action_resp.confidence}

                            # ← Gọi alert, truyền frame trước khi vẽ để ảnh bằng chứng sạch hơn
                            alert_managers[track_id].update(action_resp.class_id, display_frame)

                            if action_resp.class_id == 1:
                                self._log(f"[!!! CẢNH BÁO !!!] PHÁT HIỆN NGÃ: ID {track_id} ({action_resp.confidence*100:.1f}%)")
                            else:
                                self._log(f"Track ID {track_id}: {label} ({action_resp.confidence*100:.1f}%)")

                        except grpc.RpcError as e:
                            self._log(f"Lỗi STGCN Server: {e.details()}")

                        for _ in range(SLIDE_STEP):
                            track_buffers[track_id].popleft()

                    # Vẽ lên frame
                    action_info = latest_actions.get(track_id, {"label": "WAITING...", "conf": 0.0})
                    lbl = action_info["label"]
                    cf = action_info["conf"]

                    color = (0, 255, 0)
                    if lbl == "FALLING":
                        color = (0, 0, 255)
                    elif lbl == "LYING":
                        color = (0, 165, 255)
                    elif lbl == "WAITING...":
                        color = (0, 255, 255)

                    x1, y1 = int(pose.bbox_x1), int(pose.bbox_y1)
                    x2, y2 = int(pose.bbox_x2), int(pose.bbox_y2)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

                    text = f"ID:{track_id} {lbl} {cf*100:.0f}%"
                    cv2.putText(display_frame, text, (x1, max(0, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

                    for kpt in pose.keypoints:
                        if kpt.conf > 0.3:
                            cv2.circle(display_frame, (int(kpt.x), int(kpt.y)), 3, (255, 0, 0), -1)

                display_frame = cv2.resize(display_frame, (1280, 720))
                broadcaster.publish(display_frame)

        finally:
            camera.stop()
            pose_channel.close()
            stgcn_channel.close()
            broadcaster.stop()

        # 2. KHỞI TẠO HTTP SERVER ĐỂ XEM TRÊN WEB
        broadcaster = MjpegBroadcaster(host="0.0.0.0", port=self.cfg.http_port)
        broadcaster.start()
        self._log(f"Đã mở luồng xem trực tiếp! Hãy mở trình duyệt và truy cập: http://localhost:{self.cfg.http_port}/")

        try:
            responses = pose_stub.StreamPredict(self._request_iterator(camera))
            
            for response in responses:
                if self.stop_event.is_set():
                    break
                
                ret, display_frame = camera.read()
                if ret and display_frame is not None:
                    display_frame = display_frame.copy()
                else:
                    display_frame = None

                for pose in response.poses:
                    track_id = pose.track_id
                    
                    valid_kpts = sum(1 for kpt in pose.keypoints if kpt.conf > 0.3)
                    if valid_kpts < 5:
                        continue
                        
                    stgcn_kpts = [stgcn_pb2.Keypoint(x=k.x, y=k.y, conf=k.conf) for k in pose.keypoints]
                    pose_frame = stgcn_pb2.PoseFrame(
                        keypoints=stgcn_kpts,
                        timestamp_ms=int(time.time() * 1000)
                    )
                    
                    track_buffers[track_id].append(pose_frame)

                    if track_id not in latest_actions:
                        latest_actions[track_id] = {"label": "WAITING...", "conf": 0.0}

                    if len(track_buffers[track_id]) == MAX_FRAMES:
                        sequence = stgcn_pb2.TrackedPoseSequence(
                            cam_id=self.cfg.cam_id,
                            track_id=track_id,
                            frames=list(track_buffers[track_id])
                        )
                        
                        try:
                            action_resp = stgcn_stub.ClassifySequence(sequence)
                            label = action_resp.scores[0].label if action_resp.scores else "UNKNOWN"
                            latest_actions[track_id] = {"label": label, "conf": action_resp.confidence}

                            if action_resp.class_id == 1:
                                self._log(f"[!!! CẢNH BÁO !!!] PHÁT HIỆN NGÃ: ID {track_id} ({action_resp.confidence*100:.1f}%)")
                            else:
                                self._log(f"Track ID {track_id}: {label} ({action_resp.confidence*100:.1f}%)")
                                
                        except grpc.RpcError as e:
                            self._log(f"Lỗi STGCN Server: {e.details()}")

                        for _ in range(5):
                            track_buffers[track_id].popleft()

                    # ========================================================
                    # VẼ LÊN FRAME (Xương + Box + Nhãn)
                    # ========================================================
                    if display_frame is not None:
                        action_info = latest_actions.get(track_id, {"label": "WAITING...", "conf": 0.0})
                        lbl = action_info["label"]
                        cf = action_info["conf"]
                        
                        color = (0, 255, 0)
                        if lbl == "FALLING":
                            color = (0, 0, 255)
                        elif lbl == "LYING":
                            color = (0, 165, 255)
                        elif lbl == "WAITING...":
                            color = (0, 255, 255)
                            
                        x1, y1 = int(pose.bbox_x1), int(pose.bbox_y1)
                        x2, y2 = int(pose.bbox_x2), int(pose.bbox_y2)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                        
                        text = f"ID:{track_id} {lbl} {cf*100:.0f}%"
                        cv2.putText(display_frame, text, (x1, max(0, y1 - 10)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                        
                        for kpt in pose.keypoints:
                            if kpt.conf > 0.3:
                                cv2.circle(display_frame, (int(kpt.x), int(kpt.y)), 3, (255, 0, 0), -1)

                # ========================================================
                # XUẤT FRAME RA HTTP STREAM VÀ GHI VIDEO
                # ========================================================
                if display_frame is not None:
                    display_frame = cv2.resize(display_frame, (1280, 720))
                    
                    
                    # 2. Phát lên giao diện Web
                    broadcaster.publish(display_frame)

        finally:
            camera.stop()
            pose_channel.close()
            stgcn_channel.close()
            # out_video.release()
            broadcaster.stop() # Tắt Web Server

    def run(self):
        self._log(f"Started pipeline: Cam -> Pose({self.cfg.pose_target}) -> STGCN({self.cfg.stgcn_target})")
        while not self.stop_event.is_set():
            try:
                self._stream_once()
            except grpc.RpcError as exc:
                self._log(f"gRPC error: {exc.code().name} - {exc.details()}")
            except Exception as exc:
                self._log(f"stream error: {exc}")

            if not self.stop_event.is_set():
                time.sleep(self.cfg.reconnect_delay)

        self._log("Stopped.")

class MultiCameraPoseClient:
    def __init__(self, camera_configs: List[CameraStreamConfig]):
        if not camera_configs:
            raise ValueError("At least one camera config is required.")
        self.camera_configs = camera_configs
        self.stop_event = threading.Event()
        self.workers = [
            CameraPoseWorker(config=camera_config, stop_event=self.stop_event)
            for camera_config in camera_configs
        ]

    def run_forever(self):
        for worker in self.workers:
            worker.start()

        try:
            while any(worker.is_alive() for worker in self.workers):
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[Client] Shutdown requested.")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            for worker in self.workers:
                worker.join(timeout=2.0)

def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Multi-camera Pose & Fall Detection Client")
    parser.add_argument("--camera", action="append", default=[], help="Cấu hình camera: CAM_ID=SOURCE (VD: --camera CAM_1=0)")
    parser.add_argument("--pose-server", type=str, default="localhost:50051", help="Địa chỉ Pose server")
    parser.add_argument("--stgcn-server", type=str, default="localhost:50052", help="Địa chỉ ST-GCN server")
    parser.add_argument("--http-port", type=int, default=8080, help="Cổng để xem Livestream trên web (Mặc định 8080)")
    parser.add_argument("--fps", type=float, default=14.0, help="Target FPS (Khuyên dùng 14 để chống nghẽn)")
    return parser.parse_args()

def build_camera_configs(args) -> List[CameraStreamConfig]:
    camera_configs = []
    base_port = args.http_port
    for i, camera_arg in enumerate(args.camera):
        cam_id, raw_source = camera_arg.split("=", 1)
        source = int(raw_source) if raw_source.isdigit() else raw_source
        camera_configs.append(
            CameraStreamConfig(
                cam_id=cam_id.strip(),
                source=source,
                pose_target=args.pose_server,
                stgcn_target=args.stgcn_server,
                http_port=base_port + i,  # Nếu chạy nhiều cam, mỗi cam sẽ cộng thêm 1 port (8080, 8081...)
                target_send_fps=args.fps
            )
        )
    return camera_configs

if __name__ == "__main__":
    args = parse_args()
    configs = build_camera_configs(args)
    if not configs:
        print("Vui lòng cung cấp ít nhất 1 camera. VD: python3 edge_client.py --camera CAM_1=0")
        sys.exit(1)
        
    client = MultiCameraPoseClient(configs)
    client.run_forever()

#python3 edge_client.py   --camera CAM_1=rtsp://asilla:Asilla2024@192.168.2.172:554/1   --camera CAM_2=rtsp://asilla:Asilla2024@192.168.2.174:554/1   --pose-server localhost:50051   --stgcn-server localhost:50052   --fps 14
