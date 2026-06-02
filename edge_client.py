import sys
from pathlib import Path
import time
import numpy as np
import grpc

# Thêm đường dẫn (giữ nguyên của bạn)
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import Protobuf của ST-GCN
import protos.stgcn_pb2 as stgcn_pb2
import protos.stgcn_pb2_grpc as stgcn_pb2_grpc

def run_edge_client():
    CAM_ID = "CAM_TEST_NPY"
    SERVER_IP = "localhost"
    
    # Kết nối ST-GCN Server
    stgcn_channel = grpc.insecure_channel(f'{SERVER_IP}:50052')
    stgcn_stub = stgcn_pb2_grpc.STGCNServiceStub(stgcn_channel)
    
    print(f"[{CAM_ID}] Đã kết nối STGCN Server. Bắt đầu test file NPY...")
    
    # 1. LOAD FILE NPY
    npy_path = "/workspace/STGCN/le2i_dataset_stgcn/keypoints/normal_Home_02_video (35)_keypoints.npy"
    try:
        pose_data = np.load(npy_path)
        print(f"Đã load file NPY có shape: {pose_data.shape}") # Ví dụ: [120, 17, 3]
    except Exception as e:
        print(f"Lỗi đọc file: {e}")
        return

    # ST-GCN cần 30 frames một lần, ta sẽ cắt file npy ra thành từng đoạn 30 frames để test
    T = pose_data.shape[0]
    MAX_FRAMES = 30
    
    if T < MAX_FRAMES:
        print("File NPY quá ngắn, cần ít nhất 30 frames!")
        return

    # 2. MÔ PHỎNG DỮ LIỆU: Cắt thành từng chunk 30 frames và gửi đi
    for start_idx in range(0, T - MAX_FRAMES + 1, MAX_FRAMES):
        chunk = pose_data[start_idx : start_idx + MAX_FRAMES] # Shape: [30, 17, 3]
        
        # --- Đóng gói từ Numpy sang Protobuf ---
        frames_pb = []
        for frame_idx in range(MAX_FRAMES):
            kpts_17 = chunk[frame_idx] # Lấy 1 frame (17, 3)
            
            # Khởi tạo list Keypoint
            kpts_pb = [
                stgcn_pb2.Keypoint(x=float(pt[0]), y=float(pt[1]), conf=float(pt[2])) 
                for pt in kpts_17
            ]
            
            # Nhét vào PoseFrame
            pose_frame = stgcn_pb2.PoseFrame(
                keypoints=kpts_pb,
                timestamp_ms=int(time.time() * 1000)
            )
            frames_pb.append(pose_frame)

        # Gộp thành Sequence
        sequence = stgcn_pb2.TrackedPoseSequence(
            cam_id=CAM_ID,
            track_id=1, # Giả lập Track ID là 1
            frames=frames_pb
        )

        print(f"\nĐang gửi Chunk frame [{start_idx} : {start_idx + MAX_FRAMES}] lên ST-GCN Server...")
        
        # 3. GỌI UNARY RPC (Đưa 1 Sequence, Nhận 1 ActionResponse lập tức)
        try:
            action_resp = stgcn_stub.ClassifySequence(sequence)
            
            # 4. IN KẾT QUẢ (Theo proto mới, không còn ready hay sequence_length)
            label = "UNKNOWN"
            if len(action_resp.scores) > 0:
                label = action_resp.scores[0].label
                
            if action_resp.class_id == 1:
                print(f"[!!! CẢNH BÁO !!!] Phát hiện ngã: ID {action_resp.track_id} - Độ tin cậy: {action_resp.confidence*100:.1f}%")
            else:
                print(f"[{CAM_ID}] Track ID {action_resp.track_id}: {label} ({action_resp.confidence*100:.1f}%)")
                
        except grpc.RpcError as e:
            print(f"Lỗi STGCN Server: {e.details()}")
            
        # Nghỉ 1 giây cho dễ nhìn log trên terminal
        time.sleep(1.0)

if __name__ == '__main__':
    run_edge_client()