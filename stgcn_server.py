import grpc
import torch
import numpy as np
from concurrent import futures

# Import chuẩn theo thư mục protos/
import protos.stgcn_pb2 as pb2
import protos.stgcn_pb2_grpc as pb2_grpc

# Import hàm chuyển đổi và MAX_FRAMES
from out2in_stgcn import to_stgcn_input, MAX_FRAMES

# IMPORT MÔ HÌNH ST-GCN CỦA BẠN
from stgcn import STGCN

class RealSTGCNModel:
    def __init__(self):
        print("[ST-GCN Server] Đang load model ST-GCN thật lên GPU...")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = STGCN().to(self.device)
        
        weight_path = "/workspace/STGCN/checkpoints/le2i_v1_2_newstgcn/best.pt" 
        
        try:
            checkpoint = torch.load(weight_path, map_location=self.device)
            
            # 1. TRỎ ĐÚNG VÀO KEY 'model_state' CỦA BẠN
            if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
                state_dict = checkpoint['model_state']
            else:
                state_dict = checkpoint

            # 2. Bào gọt các tiền tố lạ (nếu có lúc train multi-GPU)
            cleaned_state_dict = {}
            for k, v in state_dict.items():
                clean_k = k.replace('module.', '').replace('model.', '').replace('net.', '')
                cleaned_state_dict[clean_k] = v

            # 3. Nạp vào model
            missing, unexpected = self.model.load_state_dict(cleaned_state_dict, strict=False)
            
            if len(missing) == 0:
                print(f"[ST-GCN Server] Load THÀNH CÔNG 100% weight từ: {weight_path}")
            else:
                print(f"[ST-GCN Server] [CẢNH BÁO] Load weight bị thiếu {len(missing)} layers.")
            
        except Exception as e:
            print(f"[ST-GCN Server] [LỖI Chí Mạng] Không thể load weights: {e}")
            
        self.model.eval()

    def predict(self, tensor_np):
        """
        Nhận vào numpy array shape [1, 3, 30, 18, 1], trả về tuple: (class_id, label, confidence)
        """
        # Chuyển numpy sang tensor và nạp vào GPU
        tensor_pt = torch.tensor(tensor_np, dtype=torch.float32).to(self.device)
        
        # Gọi thẳng hàm tiện ích trong file stgcn.py của bạn
        results = self.model.predict_label(tensor_pt)
        
        # results trả về là list of dicts. Vì batch=1 nên ta lấy phần tử đầu tiên.
        # Ví dụ: [{"class_id": 1, "label": "falling", "confidence": 0.92, ...}]
        res = results[0]
        
        return res['class_id'], res['label'].upper(), res['confidence']

class STGCNServiceServicer(pb2_grpc.STGCNServiceServicer):
    def __init__(self):
        # Lắp não mô hình thật vào đây
        self.model = RealSTGCNModel()
        print("[ST-GCN Server] Đã khởi động ở chế độ Stateless! Sẵn sàng nhận Sequence...")

    def ClassifySequence(self, request, context):
        cam_id = request.cam_id
        track_id = request.track_id
        frames = request.frames 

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
