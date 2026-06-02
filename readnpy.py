import numpy as np

# Thay đổi đường dẫn này thành đường dẫn thực tế tới file của bạn
file_path = '/workspace/STGCN/le2i_dataset/keypoints/falling_Coffee_room_01_video (5)_keypoints.npy'

try:
    # Đọc dữ liệu từ file .npy
    data = np.load(file_path)

    # In ra các thông tin cơ bản để kiểm tra
    print("=== THÔNG TIN FILE ===")
    print(f"Kích thước mảng (shape): {data.shape}")
    print(f"Kiểu dữ liệu (dtype): {data.dtype}")
    print("-" * 20)
    
    # In ra dữ liệu bên trong (có thể rất dài nên NumPy sẽ tự động rút gọn khi in)
    print("=== DỮ LIỆU ===")
    print(data)

except FileNotFoundError:
    print(f"Không tìm thấy file tại đường dẫn: {file_path}")
except Exception as e:
    print(f"Có lỗi xảy ra: {e}")