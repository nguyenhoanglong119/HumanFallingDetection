"""
out2in_stgcn.py
---------------
Chuyển đổi output của YOLOv8-Pose sang input của ST-GCN.

    Input  : np.ndarray shape [T, 17, 3]   (COCO-17, x, y, conf)
    Output : np.ndarray shape [1, 3, T_fixed, 18, 1]   (N, C, T, V, M)

Bước trung gian quan trọng:
    COCO-17  →  thêm neck  →  OpenPose-18  →  reorder về đúng thứ tự OpenPose
"""

import numpy as np


MAX_FRAMES = 30   # T = 30 frames @ 10fps = 3 giây context

# ---------------------------------------------------------------------------
# COCO-17 index
# ---------------------------------------------------------------------------
COCO = {
    "nose":            0,
    "left_eye":        1,  "right_eye":       2,
    "left_ear":        3,  "right_ear":        4,
    "left_shoulder":   5,  "right_shoulder":   6,
    "left_elbow":      7,  "right_elbow":      8,
    "left_wrist":      9,  "right_wrist":     10,
    "left_hip":       11,  "right_hip":       12,
    "left_knee":      13,  "right_knee":      14,
    "left_ankle":     15,  "right_ankle":     16,
}

# ---------------------------------------------------------------------------
# OpenPose-18 index
# ---------------------------------------------------------------------------
OPENPOSE = {
    "nose":            0,
    "neck":            1,
    "right_shoulder":  2,   "right_elbow":     3,   "right_wrist":    4,
    "left_shoulder":   5,   "left_elbow":      6,   "left_wrist":     7,
    "right_hip":       8,   "right_knee":      9,   "right_ankle":   10,
    "left_hip":       11,   "left_knee":      12,   "left_ankle":    13,
    "right_eye":      14,   "left_eye":       15,
    "right_ear":      16,   "left_ear":       17,
}

COCO_TO_OPENPOSE = {
    "nose":           (COCO["nose"],           OPENPOSE["nose"]),
    "right_shoulder": (COCO["right_shoulder"], OPENPOSE["right_shoulder"]),
    "right_elbow":    (COCO["right_elbow"],    OPENPOSE["right_elbow"]),
    "right_wrist":    (COCO["right_wrist"],    OPENPOSE["right_wrist"]),
    "left_shoulder":  (COCO["left_shoulder"],  OPENPOSE["left_shoulder"]),
    "left_elbow":     (COCO["left_elbow"],     OPENPOSE["left_elbow"]),
    "left_wrist":     (COCO["left_wrist"],     OPENPOSE["left_wrist"]),
    "right_hip":      (COCO["right_hip"],      OPENPOSE["right_hip"]),
    "right_knee":     (COCO["right_knee"],     OPENPOSE["right_knee"]),
    "right_ankle":    (COCO["right_ankle"],    OPENPOSE["right_ankle"]),
    "left_hip":       (COCO["left_hip"],       OPENPOSE["left_hip"]),
    "left_knee":      (COCO["left_knee"],      OPENPOSE["left_knee"]),
    "left_ankle":     (COCO["left_ankle"],     OPENPOSE["left_ankle"]),
    "right_eye":      (COCO["right_eye"],      OPENPOSE["right_eye"]),
    "left_eye":       (COCO["left_eye"],       OPENPOSE["left_eye"]),
    "right_ear":      (COCO["right_ear"],      OPENPOSE["right_ear"]),
    "left_ear":       (COCO["left_ear"],       OPENPOSE["left_ear"]),
}


def coco17_to_openpose18(keypoints: np.ndarray) -> np.ndarray:
    T = keypoints.shape[0]
    out = np.zeros((T, 18, 3), dtype=np.float32)

    for joint_name, (coco_idx, op_idx) in COCO_TO_OPENPOSE.items():
        out[:, op_idx, :] = keypoints[:, coco_idx, :]

    ls = keypoints[:, COCO["left_shoulder"],  :]
    rs = keypoints[:, COCO["right_shoulder"], :]
    out[:, OPENPOSE["neck"], 0] = (ls[:, 0] + rs[:, 0]) / 2.0
    out[:, OPENPOSE["neck"], 1] = (ls[:, 1] + rs[:, 1]) / 2.0
    out[:, OPENPOSE["neck"], 2] = np.minimum(ls[:, 2], rs[:, 2])

    return out


def root_center(keypoints: np.ndarray) -> np.ndarray:
    out = keypoints.copy()
    V   = out.shape[1]

    lh_idx = OPENPOSE["left_hip"]  if V == 18 else COCO["left_hip"]
    rh_idx = OPENPOSE["right_hip"] if V == 18 else COCO["right_hip"]

    lh = out[:, lh_idx, :]
    rh = out[:, rh_idx, :]

    both  = (lh[:, 2] > 0) & (rh[:, 2] > 0)
    left  = (lh[:, 2] > 0) & ~both
    right = (rh[:, 2] > 0) & ~both

    root_x = np.zeros(out.shape[0], dtype=np.float32)
    root_y = np.zeros(out.shape[0], dtype=np.float32)

    root_x[both]  = (lh[both, 0]  + rh[both, 0])  / 2.0
    root_y[both]  = (lh[both, 1]  + rh[both, 1])  / 2.0
    root_x[left]  = lh[left,  0]
    root_y[left]  = lh[left,  1]
    root_x[right] = rh[right, 0]
    root_y[right] = rh[right, 1]

    out[:, :, 0] -= root_x[:, np.newaxis]
    out[:, :, 1] -= root_y[:, np.newaxis]

    return out


def pad_or_sample(keypoints: np.ndarray, max_frames: int = MAX_FRAMES) -> np.ndarray:
    """
    - T < max_frames : zero-pad ở cuối
    - T > max_frames : uniform sample
    - T = max_frames : giữ nguyên
    """
    T, V, C = keypoints.shape

    if T == max_frames:
        return keypoints
    if T < max_frames:
        pad = np.zeros((max_frames - T, V, C), dtype=np.float32)
        return np.concatenate([keypoints, pad], axis=0)

    indices = np.linspace(0, T - 1, max_frames, dtype=int)
    return keypoints[indices]


def to_stgcn_input(keypoints: np.ndarray, max_frames: int = MAX_FRAMES) -> np.ndarray:
    """
    Pipeline đầy đủ: [T, 17, 3] -> [1, 3, max_frames, 18, 1]

    Các bước:
        1. COCO-17  →  OpenPose-18  (thêm neck)
        2. Root centering           (mid-hip làm gốc)
        3. Temporal normalization   (pad hoặc uniform sample)
        4. Reshape                  (N, C, T, V, M)
    """
    kpts = coco17_to_openpose18(keypoints)      # [T, 18, 3]
    kpts = root_center(kpts)                     # [T, 18, 3]
    kpts = pad_or_sample(kpts, max_frames)       # [max_frames, 18, 3]

    tensor = kpts.transpose(2, 0, 1)            # [3, max_frames, 18]
    tensor = np.expand_dims(tensor, axis=-1)     # [3, max_frames, 18, 1]
    tensor = np.expand_dims(tensor, axis=0)      # [1, 3, max_frames, 18, 1]

    return tensor.astype(np.float32)


if __name__ == "__main__":
    import sys, os

    if len(sys.argv) < 2:
        print("Usage: python3 out2in_stgcn.py <file_input.npy>")
        sys.exit(1)

    input_file = sys.argv[1]
    if not os.path.exists(input_file):
        print(f"Lỗi: Không tìm thấy '{input_file}'")
        sys.exit(1)

    real_data = np.load(input_file)
    result    = to_stgcn_input(real_data, max_frames=MAX_FRAMES)

    output_file = input_file.replace("keypoints.npy", "stgcn.npy")
    if output_file == input_file:
        output_file = input_file.replace(".npy", "_stgcn.npy")

    np.save(output_file, result)
    print(f"Input : {real_data.shape}")
    print(f"Output: {result.shape}")
    print(f"Saved : {output_file}")