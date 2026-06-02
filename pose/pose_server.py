import sys
import threading
from concurrent import futures
from pathlib import Path

import cv2
import grpc
import numpy as np

POSE_DIR = Path(__file__).resolve().parent
if str(POSE_DIR) not in sys.path:
    sys.path.insert(0, str(POSE_DIR))

import pose_pb2 as pb2
import pose_pb2_grpc as pb2_grpc
from pose_estimator import PoseEstimator, PoseEstimatorConfig


class PoseServiceServicer(pb2_grpc.PoseServiceServicer):
    def __init__(self):
        self.estimator = PoseEstimator(
            PoseEstimatorConfig(
                model_size="n",
                device="cuda",
                use_tensorrt=True,
                enable_tracking=True,
                use_model_tracker=False,
                persist_tracks=False,
                imgsz=640,
            )
        )
        self._camera_states = {}
        self._inference_lock = threading.Lock()
        print("[Pose Server] Shared pose model loaded. Waiting for camera streams...")

    def _infer_tracks_for_camera(self, cam_id: str, frame: np.ndarray, width: int, height: int):
        with self._inference_lock:
            is_new_camera = cam_id not in self._camera_states
            self.estimator.set_tracking_state(self._camera_states.get(cam_id))
            tracks = self.estimator.infer_tracks(frame, width, height)
            self._camera_states[cam_id] = self.estimator.get_tracking_state()

        if is_new_camera:
            print(f"[Pose Server] Registered camera stream: {cam_id}")
        return tracks

    def StreamPredict(self, request_iterator, context):
        for request in request_iterator:
            cam_id = (request.cam_id or "default").strip()

            nparr = np.frombuffer(request.image_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            height, width = frame.shape[:2]

            try:
                tracks = self._infer_tracks_for_camera(cam_id, frame, width, height)
            except Exception as exc:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"Pose inference failed for {cam_id}: {exc}")
                raise

            proto_poses = []
            for track in tracks:
                pb_kpts = [
                    pb2.Keypoint(x=float(kpt[0]), y=float(kpt[1]), conf=float(kpt[2]))
                    for kpt in track["kpts"]
                ]
                bbox = track.get("bbox") or (0, 0, 0, 0)
                proto_poses.append(
                    pb2.TrackedPose(
                        track_id=int(track["id"]),
                        keypoints=pb_kpts,
                        bbox_x1=float(bbox[0]),
                        bbox_y1=float(bbox[1]),
                        bbox_x2=float(bbox[2]),
                        bbox_y2=float(bbox[3]),
                        conf=float(track["conf"]),
                    )
                )

            yield pb2.PoseResponse(cam_id=cam_id, poses=proto_poses)


def serve(bind_address: str = "[::]:50051", max_workers: int = 8):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb2_grpc.add_PoseServiceServicer_to_server(PoseServiceServicer(), server)
    server.add_insecure_port(bind_address)
    server.start()
    print(f"[Pose Server] Listening on {bind_address}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
