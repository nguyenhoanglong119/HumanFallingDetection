import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Union

import cv2
import grpc

POSE_DIR = Path(__file__).resolve().parent
ROOT_DIR = POSE_DIR.parent
if str(POSE_DIR) not in sys.path:
    sys.path.insert(0, str(POSE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pose_pb2 as pb2
import pose_pb2_grpc as pb2_grpc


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
    grpc_target: str = "localhost:50051"
    target_send_fps: float = 12.0
    jpeg_quality: int = 80
    startup_delay: float = 1.0
    reconnect_delay: float = 3.0


class CameraPoseWorker(threading.Thread):
    def __init__(self, config: CameraStreamConfig, stop_event: threading.Event):
        super().__init__(daemon=True, name=f"pose-client-{config.cam_id}")
        self.cfg = config
        self.stop_event = stop_event

    def _log(self, message: str):
        print(f"[Pose Client][{self.cfg.cam_id}] {message}")

    def _request_iterator(self, camera: ThreadedCamera) -> Iterable[pb2.ImageRequest]:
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
            ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)],
            )
            if not ok:
                continue

            yield pb2.ImageRequest(cam_id=self.cfg.cam_id, image_data=buffer.tobytes())

    def _stream_once(self):
        camera = ThreadedCamera(self.cfg.source)
        if not camera.is_opened():
            camera.stop()
            raise RuntimeError(f"Cannot open camera source: {self.cfg.source}")

        time.sleep(self.cfg.startup_delay)
        channel = grpc.insecure_channel(self.cfg.grpc_target)
        stub = pb2_grpc.PoseServiceStub(channel)

        try:
            responses = stub.StreamPredict(self._request_iterator(camera))
            started_at = time.time()
            responses_seen = 0

            for response in responses:
                if self.stop_event.is_set():
                    break

                responses_seen += 1
                elapsed = max(time.time() - started_at, 1e-6)
                stream_fps = responses_seen / elapsed
                num_persons = len(response.poses)
                suffix = ""
                if num_persons > 0:
                    first_person = response.poses[0]
                    valid_kpts = sum(1 for kpt in first_person.keypoints if kpt.conf > 0.3)
                    suffix = f" | track={first_person.track_id} visible={valid_kpts}/17"
                self._log(f"fps={stream_fps:.1f} persons={num_persons}{suffix}")
        finally:
            camera.stop()
            channel.close()

    def run(self):
        self._log(f"Starting stream -> {self.cfg.grpc_target} ({self.cfg.source})")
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
            print("\n[Pose Client] Shutdown requested.")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            for worker in self.workers:
                worker.join(timeout=2.0)


def parse_camera_source(raw_source: str) -> Union[str, int]:
    source = raw_source.strip()
    if source.isdigit():
        return int(source)
    return source


def parse_camera_arg(camera_arg: str, grpc_target: str, fps: float, jpeg_quality: int) -> CameraStreamConfig:
    if "=" not in camera_arg:
        raise ValueError(f"Invalid --camera value '{camera_arg}'. Expected CAM_ID=SOURCE.")
    cam_id, raw_source = camera_arg.split("=", 1)
    cam_id = cam_id.strip()
    raw_source = raw_source.strip()
    if not cam_id or not raw_source:
        raise ValueError(f"Invalid --camera value '{camera_arg}'.")
    source = parse_camera_source(raw_source)
    return CameraStreamConfig(
        cam_id=cam_id,
        source=source,
        grpc_target=grpc_target,
        target_send_fps=fps,
        jpeg_quality=jpeg_quality,
    )


def load_camera_configs_from_file(config_path: str, grpc_target: str, fps: float, jpeg_quality: int) -> List[CameraStreamConfig]:
    payload = json.loads(Path(config_path).read_text())
    cameras = payload.get("cameras", payload)
    configs = []
    for item in cameras:
        configs.append(
            CameraStreamConfig(
                cam_id=str(item["cam_id"]),
                source=parse_camera_source(str(item["source"])),
                grpc_target=str(item.get("grpc_target", grpc_target)),
                target_send_fps=float(item.get("target_send_fps", fps)),
                jpeg_quality=int(item.get("jpeg_quality", jpeg_quality)),
                startup_delay=float(item.get("startup_delay", 1.0)),
                reconnect_delay=float(item.get("reconnect_delay", 3.0)),
            )
        )
    return configs


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-camera pose streaming client")
    parser.add_argument(
        "--camera",
        action="append",
        default=[],
        help="Camera definition in the form CAM_ID=SOURCE. Repeat for multiple cameras.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON file containing camera definitions.")
    parser.add_argument("--server", type=str, default="localhost:50051", help="Pose server host:port")
    parser.add_argument("--fps", type=float, default=12.0, help="Target send FPS per camera")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality per frame")
    return parser.parse_args()


def build_camera_configs(args) -> List[CameraStreamConfig]:
    camera_configs = [
        parse_camera_arg(camera_arg, args.server, args.fps, args.jpeg_quality)
        for camera_arg in args.camera
    ]
    if args.config:
        camera_configs.extend(
            load_camera_configs_from_file(
                args.config,
                args.server,
                args.fps,
                args.jpeg_quality,
            )
        )
    return camera_configs


def run_client():
    args = parse_args()
    camera_configs = build_camera_configs(args)
    if not camera_configs:
        raise SystemExit("No cameras configured. Use --camera CAM_ID=SOURCE or --config cameras.json.")

    client = MultiCameraPoseClient(camera_configs)
    client.run_forever()


if __name__ == "__main__":
    run_client()
