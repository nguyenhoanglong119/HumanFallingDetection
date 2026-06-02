
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gcn import STGCN

def export_stgcn():
    # 💡 ĐỔI THÀNH CPU ĐỂ NE LỖI BẤT ĐỒNG BỘ THIẾT BỊ TRONG ST-GCN
    device = torch.device('cpu') 
    
    checkpoint_path = "/workspace/STGCN/checkpoints/le2i_v1_2_newstgcn/best.pt"
    onnx_path = "/workspace/STGCN/checkpoints/le2i_v1_2_newstgcn/best.onnx"

    if not Path(checkpoint_path).exists():
        print(f"❌ LỖI: Không tìm thấy file {checkpoint_path}")
        return

    print("Đang khởi tạo model ST-GCN trên CPU...")
    model = STGCN(
        num_classes=3,
        in_channels=3,
        graph_args={'strategy': 'spatial', 'max_hop': 1},
        dropout=0.5
    ).to(device)

    print("Đang load weights...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # Tạo Dummy input cũng trên CPU
    dummy_input = torch.randn(1, 3, 30, 18, 1).to(device)

    print("Đang convert sang ONNX...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )
    print(f"✅ Đã export ONNX thành công tại: {onnx_path}")

if __name__ == "__main__":
    export_stgcn()