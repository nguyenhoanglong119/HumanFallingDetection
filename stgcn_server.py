import grpc
import numpy as np
from concurrent import futures

# Import chuẩn theo thư mục protos/
import protos.stgcn_pb2 as pb2
import protos.stgcn_pb2_grpc as pb2_grpc

# Import hàm chuyển đổi của bạn
from out2in_stgcn import to_stgcn_input, MAX_FRAMES

class DummySTGCNModel:
    """Giả lập mô hình ST-GCN thật của bạn"""
    def predict(self, tensor):
        # Tensor đầu vào sẽ có shape: (1, 3, 30, 18, 1)
        # TODO: Viết code đẩy tensor vào model PyTorch/TensorRT ở đây
        return 0, "NORMAL", 0.98

class STGCNServiceServicer(pb2_grpc.STGCNServiceServicer):
    def __init__(self):
        self.model = DummySTGCNModel()
        print("[ST-GCN Server] Đã khởi động ở chế độ Stateless! Sẵn sàng nhận Sequence...")

    def ClassifySequence(self, request, context):
        cam_id = request.cam_id
        track_id = request.track_id
        frames = request.frames # Danh sách 30 PoseFrame

        if len(frames) == 0:
            return pb2.ActionResponse()

        # 1. Trích xuất list Protobuf thành Numpy Array
        kpts_list = []
        for frame in frames:
            frame_kpts = [[k.x, k.y, k.conf] for k in frame.keypoints]
            kpts_list.append(frame_kpts)
        
        kpts_seq = np.array(kpts_list, dtype=np.float32)

        # 2. Gọi hàm biến đổi của bạn [30, 17, 3] -> [1, 3, 30, 18, 1]
        stgcn_tensor = to_stgcn_input(kpts_seq, max_frames=MAX_FRAMES)

        # 3. Chạy Model ST-GCN và trả kết quả
        class_id, label, conf = self.model.predict(stgcn_tensor)

        return pb2.ActionResponse(
            cam_id=cam_id,
            track_id=track_id,
            class_id=class_id,
            confidence=conf,
            scores=[pb2.ClassScore(class_id=class_id, label=label, confidence=conf)]
        )

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    pb2_grpc.add_STGCNServiceServicer_to_server(STGCNServiceServicer(), server)
    server.add_insecure_port('[::]:50052')
    server.start()
    print("gRPC ST-GCN Server đang lắng nghe tại port 50052...")
    server.wait_for_termination()

if __name__ == '__main__':
    serve()