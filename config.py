# config.py
# ─────────────────────────────────────────────────────────────────────────────
# Cấu hình tập trung cho toàn bộ project Fall Detection
# ─────────────────────────────────────────────────────────────────────────────

# ── Class Definitions ────────────────────────────────────────────────────────

LABEL_MAP = {
    0: "normal",
    1: "falling",
    2: "lying",
}

CLASS_TO_IDX = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES  = len(LABEL_MAP)   # = 3

# ── Model Config ─────────────────────────────────────────────────────────────

MODEL_CONFIG = {
    "num_classes": NUM_CLASSES,
    "in_channels": 3,
    "dropout": 0.5,
    "graph_args": {
        "strategy": "spatial",
        "max_hop": 1,
    },
}

# ── Input Config ─────────────────────────────────────────────────────────────

INPUT_CONFIG = {
    "target_fps":  10,    # downsample về 10fps
    "num_frames":  30,    # T = 30 frames = 3 giây @ 10fps
    "num_joints":  18,    # V — OpenPose 18 joints
    "num_persons": 1,     # M
}

# ── Training Config ──────────────────────────────────────────────────────────

TRAIN_CONFIG = {
    "batch_size":    16,
    "num_epochs":    100,
    "learning_rate": 1e-3,
    "weight_decay":  1e-4,
    "lr_scheduler":  "cosine",
    "lr_step_size":  20,
    "lr_gamma":      0.1,
    "seed":          42,
}

# ── Inference Config ─────────────────────────────────────────────────────────

INFER_CONFIG = {
    "confidence_threshold": 0.5,
    "device": "cuda",
}

# ── Alert Logic ──────────────────────────────────────────────────────────────
# falling → lying trong vòng alert_window_sec → trigger alert

ALERT_CONFIG = {
    "alert_window_sec":  5,   # sau FALLING, chờ tối đa 5 giây
    "min_fall_frames":   3,   # phải detect FALLING ít nhất 3 lần liên tiếp
    "min_lying_frames":  3,   # phải detect LYING ít nhất 3 lần liên tiếp
}

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Project Config ===")
    print(f"Num classes : {NUM_CLASSES}")
    print(f"Label map   : {LABEL_MAP}")
    print(f"Class->idx  : {CLASS_TO_IDX}")
    print(f"Input config: {INPUT_CONFIG}")
    print(f"Alert config: {ALERT_CONFIG}")