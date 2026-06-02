"""
prepare_le2i_keypoints.py
--------------------------
Xử lý video Le2i đã cắt thành file .npy cho ST-GCN training.

Input:
    /workspace/STGCN/le2iiiiiiii/normal/
    /workspace/STGCN/le2iiiiiiii/falling/
    /workspace/STGCN/le2iiiiiiii/lying/

Output:
    le2i_dataset/
    ├── keypoints/   ← [T, 17, 3]
    ├── stgcn/       ← [1, 3, 30, 18, 1]
    └── labels.csv

Usage:
    python3 prepare_le2i_keypoints.py --test
    python3 prepare_le2i_keypoints.py
    python3 prepare_le2i_keypoints.py --verify
"""

import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))
from pose import DEFAULT_POSE_MODEL_SIZE, PoseEstimator, PoseEstimatorConfig
from gcn import to_stgcn_input, MAX_FRAMES


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path("/workspace/STGCN")

CLASS_DIRS = {
    0: BASE_DIR / "normal_stgcn",
    1: BASE_DIR / "falling_stgcn",
    2: BASE_DIR / "lying_stgcn",
}

CLASS_NAMES = {0: "normal", 1: "falling", 2: "lying"}

OUTPUT_DIR  = Path("le2i_dataset_stgcn")
TARGET_FPS  = 10    # downsample về 10fps


# ─────────────────────────────────────────────────────────────────────────────
# Collect videos
# ─────────────────────────────────────────────────────────────────────────────

def get_video_list() -> list:
    videos = []
    for label, folder in CLASS_DIRS.items():
        if not folder.exists():
            print(f"  ⚠ Không tìm thấy: {folder}")
            continue
        for vp in sorted(folder.glob("*.mp4")):
            videos.append({
                "video_path": vp,
                "filename":   vp.name,
                "stem":       vp.stem,
                "label":      label,
                "class":      CLASS_NAMES[label],
            })
    return videos


# ─────────────────────────────────────────────────────────────────────────────
# Process
# ─────────────────────────────────────────────────────────────────────────────

def process(test_mode: bool = False):
    kpt_dir   = OUTPUT_DIR / "keypoints"
    stgcn_dir = OUTPUT_DIR / "stgcn"
    kpt_dir.mkdir(parents=True, exist_ok=True)
    stgcn_dir.mkdir(parents=True, exist_ok=True)

    videos = get_video_list()

    if test_mode:
        by_class = defaultdict(list)
        for v in videos:
            by_class[v["label"]].append(v)
        videos = []
        for label in sorted(by_class.keys()):
            videos.extend(by_class[label][:2])
        print(f"⚡ TEST MODE: {len(videos)} video (2/class)\n")

    print(f"{'='*55}")
    print(f"  Le2i — Extract Keypoints")
    print(f"  Total  : {len(videos)} videos")
    print(f"  Normal : {sum(v['label']==0 for v in videos)}")
    print(f"  Falling: {sum(v['label']==1 for v in videos)}")
    print(f"  Lying  : {sum(v['label']==2 for v in videos)}")
    print(f"  FPS    : {TARGET_FPS}fps  →  T={MAX_FRAMES} frames")
    print(f"{'='*55}\n")

    print("Khởi tạo YOLOv8-Pose...")
    estimator = PoseEstimator(PoseEstimatorConfig(
        model_size=DEFAULT_POSE_MODEL_SIZE,
        device="cuda",
        conf_threshold=0.5,
        kpt_conf_threshold=0.3,
        max_persons=1,
        target_fps=TARGET_FPS,   # 10fps
    ))

    records = []

    for i, v in enumerate(videos, 1):
        video_path = v["video_path"]
        stem       = v["stem"]
        label      = v["label"]
        prefixed_stem = f"{v['class']}_{stem}"
        kpt_path   = kpt_dir   / f"{prefixed_stem}_keypoints.npy"
        stgcn_path = stgcn_dir / f"{prefixed_stem}_stgcn.npy"

        print(f"[{i:3d}/{len(videos)}] [{v['class'].upper():<7}] {v['filename']}")

        # ── Bước A: Video → Keypoints [T, 17, 3] ──
        if kpt_path.exists():
            print(f"    ↩ Keypoints đã có.")
            keypoints = np.load(kpt_path)
        else:
            try:
                keypoints = estimator.process_video(str(video_path))
                np.save(kpt_path, keypoints)
                print(f"    ✓ Keypoints: {keypoints.shape}")
            except Exception as e:
                print(f"    ✗ Pose estimation lỗi: {e}")
                continue

        # ── Bước B: Keypoints → STGCN input [1, 3, 30, 18, 1] ──
        if stgcn_path.exists():
            print(f"    ↩ STGCN input đã có.")
        else:
            try:
                stgcn_input = to_stgcn_input(keypoints, max_frames=MAX_FRAMES)
                np.save(stgcn_path, stgcn_input)
                print(f"    ✓ STGCN: {stgcn_input.shape}")
            except Exception as e:
                print(f"    ✗ Input adjustment lỗi: {e}")
                continue

        records.append({
            "filename":   v["filename"],
            "stem":       prefixed_stem,
            "class":      v["class"],
            "label":      label,
            "kpt_path":   str(kpt_path),
            "stgcn_path": str(stgcn_path),
        })

    if records:
        df       = pd.DataFrame(records)
        csv_path = OUTPUT_DIR / "labels.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n{'─'*45}")
        print(f"  labels.csv : {csv_path}")
        print(f"  Total      : {len(df)}")
        print(f"  Normal     : {(df['label']==0).sum()}")
        print(f"  Falling    : {(df['label']==1).sum()}")
        print(f"  Lying      : {(df['label']==2).sum()}")
        print(f"{'─'*45}\n")
    else:
        print("⚠ Không có file nào được xử lý.")

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Verify
# ─────────────────────────────────────────────────────────────────────────────

def verify():
    csv_path = OUTPUT_DIR / "labels.csv"
    if not csv_path.exists():
        print("⚠ labels.csv không tồn tại.")
        return

    df = pd.read_csv(csv_path)
    expected_shape = (1, 3, MAX_FRAMES, 18, 1)

    print(f"\n{'='*55}")
    print(f"  Dataset Verification")
    print(f"  Total  : {len(df)}")
    print(f"  Normal : {(df['label']==0).sum()}")
    print(f"  Falling: {(df['label']==1).sum()}")
    print(f"  Lying  : {(df['label']==2).sum()}")
    print(f"  Expected shape: {expected_shape}")
    print(f"\n  Checking shapes...")

    ok, bad = 0, 0
    for _, row in df.iterrows():
        p = Path(row["stgcn_path"])
        if p.exists() and np.load(p).shape == expected_shape:
            ok += 1
        else:
            actual = np.load(p).shape if p.exists() else "missing"
            print(f"  ✗ {p.name}: {actual}")
            bad += 1

    print(f"  ✓ OK   : {ok}")
    print(f"  ✗ Bad  : {bad}")
    print(f"{'='*55}")
    print("  🎉 Sẵn sàng training!\n" if ok == len(df) else "  ⚠ Có file lỗi.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test",   action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--outdir", type=str, default="le2i_dataset_stgcn")
    args = parser.parse_args()

    OUTPUT_DIR = Path(args.outdir)

    if args.verify:
        verify()
    else:
        process(test_mode=args.test)
