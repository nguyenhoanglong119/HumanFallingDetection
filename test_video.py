"""
test_video.py
-------------
Test pipeline đầu cuối trên 1 video thực:
    Video → YOLOv8-Pose → Keypoints → ST-GCN → Prediction

Usage:
    python3 test_video.py --video /path/to/video.mp4
    python3 test_video.py --video /path/to/video.mp4 --weights model.pt
    python3 test_video.py --video /path/to/video.mp4 --sliding
"""

import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pose import DEFAULT_POSE_MODEL_SIZE, PoseEstimator, PoseEstimatorConfig
from gcn import to_stgcn_input, MAX_FRAMES
from infer import FallDetector
from config import LABEL_MAP


def test_single_video(video_path: str, weights: str = None, sliding: bool = False, step: int = 75):

    print(f"\n{'='*55}")
    print(f"  Test Pipeline on Video")
    print(f"{'='*55}")
    print(f"  Video   : {video_path}")
    print(f"  Weights : {weights or 'random (no weights)'}")
    print(f"  Mode    : {'sliding window' if sliding else 'single clip'}")
    print(f"{'='*55}\n")

    # ── Bước 1: Pose Estimation ──
    print("[1/3] Extracting keypoints...")
    config = PoseEstimatorConfig(
        model_size=DEFAULT_POSE_MODEL_SIZE,
        device="cuda",
        conf_threshold=0.5,
        kpt_conf_threshold=0.3,
        max_persons=1,
        target_fps=15,
    )
    estimator = PoseEstimator(config)
    keypoints = estimator.process_video(video_path)
    summary = estimator.get_summary(keypoints)
    print(f"  ✓ Keypoints : {keypoints.shape}")
    print(f"  ✓ Missing   : {summary['missing_frames_pct']}")
    print(f"  ✓ Mean conf : {summary['mean_confidence']:.3f}\n")

    # ── Bước 2: Input Adjustment ──
    print("[2/3] Converting to ST-GCN input...")
    stgcn_input = to_stgcn_input(keypoints, max_frames=MAX_FRAMES)
    print(f"  ✓ STGCN input : {stgcn_input.shape}\n")

    # ── Bước 3: Inference ──
    print("[3/3] Running inference...")
    detector = FallDetector(weights_path=weights, device="cuda", threshold=0.5)
    detector.model.eval()

    if sliding:
        results = detector.predict_sliding_window(keypoints, window_size=MAX_FRAMES, step=step)
        print(f"\n── Sliding Window Results ──────────────────────")
        print(f"  {'Window':<18} {'Label':<10} {'Conf'}")
        print(f"  {'─'*50}")
        non_normal = 0
        for r in results:
            marker = " ◄ ALERT" if r["predicted_class"] != 0 else ""
            print(f"  [{r['frame_start']:4d}-{r['frame_end']:4d}]     {r['label']:<10} {r['confidence']:.4f}{marker}")
            if r["predicted_class"] != 0:
                non_normal += 1
        total = len(results)
        print(f"\n  Non-normal detected in {non_normal}/{total} windows ({non_normal/total*100:.1f}%)")

    else:
        # ── Predict trực tiếp từ numpy array ──
        x = torch.tensor(stgcn_input, dtype=torch.float32).to(detector.device)
        t0 = time.time()
        with torch.no_grad():
            logits = detector.model(x)
            proba  = F.softmax(logits, dim=-1)[0].cpu().numpy()
        ms = (time.time() - t0) * 1000

        predicted_class = int(proba.argmax())
        confidence      = float(proba[predicted_class])
        label           = LABEL_MAP.get(predicted_class, str(predicted_class)).upper()

        if predicted_class == 0:
            color = "\033[92m"
        elif predicted_class == 1:
            color = "\033[91m"
        else:
            color = "\033[93m"
        reset = "\033[0m"
        print(f"\n  {'─'*45}")
        print(f"  Prediction  : {color}{label}{reset}")
        print(f"  Confidence  : {confidence*100:.2f}%")
        for i, p in enumerate(proba):
            name = LABEL_MAP.get(i, str(i)).upper()
            print(f"  P({name:<7}) : {p:.4f}")
        print(f"  Inference   : {ms:.1f} ms")
        print(f"  {'─'*45}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test fall detection pipeline on a video")
    parser.add_argument("--video",   type=str, required=True, help="Đường dẫn video")
    parser.add_argument("--weights", type=str, default=None,  help="Đường dẫn weights .pt (optional)")
    parser.add_argument("--sliding", action="store_true",     help="Dùng sliding window")
    parser.add_argument("--step",    type=int, default=75,    help="Sliding window step (default 75)")
    args = parser.parse_args()

    test_single_video(
        video_path=args.video,
        weights=args.weights,
        sliding=args.sliding,
        step=args.step,
    )
