"""
inference.py
------------
End-to-end Fall Detection Inference Pipeline.
Hỗ trợ cả PyTorch (.pt) và TensorRT (.engine) siêu tốc độ.

Pipeline:
    .npy file [T, 17, 3] -> Input Adjustment -> ST-GCN -> Softmax -> Prediction

Usage:
    # Chạy bằng TensorRT Engine (Khuyên dùng trên Jetson)
    python3 inference.py --npy path/to/keypoints.npy --weights path/to/model.engine

    # Chạy bằng PyTorch thông thường
    python3 inference.py --npy path/to/keypoints.npy --weights path/to/model.pt
"""

import torch
import torch.nn.functional as F
import numpy as np
import argparse
import time
from collections import Counter
from pathlib import Path

from gcn import STGCN, to_stgcn_input, MAX_FRAMES
from config import LABEL_MAP, NUM_CLASSES

try:
    import tensorrt as trt
except Exception:
    trt = None

# ── Labels ────────────────────────────────────────────────────────────────────
CLASS_NAMES = {k: v.upper() for k, v in LABEL_MAP.items()}

CLASS_COLORS = {   
    0: "\033[92m",  # normal  - xanh lá
    1: "\033[91m",  # falling - đỏ
    2: "\033[93m",  # lying   - vàng
}
RESET = "\033[0m"


def safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except OSError:
        pass


def majority_vote_history_frames(window_size: int, step: int, num_windows: int) -> int:
    window_size = max(1, int(window_size))
    step = max(1, int(step))
    num_windows = max(1, int(num_windows))
    return window_size + step * (num_windows - 1)


# ─────────────────────────────────────────────────────────────────────────────
# FallDetector — class chính
# ─────────────────────────────────────────────────────────────────────────────

class FallDetector:
    def __init__(
        self,
        weights_path: str = None,
        device: str = None,
        threshold: float = 0.5,
        num_classes: int = NUM_CLASSES,
        max_frames: int = MAX_FRAMES,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            safe_print("[FallDetector] CUDA không khả dụng, fallback sang CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.threshold = threshold
        self.max_frames = int(max_frames)
        self.num_classes = num_classes
        
        safe_print(f"[FallDetector] Device: {self.device}")

        self.is_trt = weights_path and str(weights_path).endswith('.engine')

        if self.is_trt:
            self._load_trt_engine(weights_path)
        else:
            self.model = STGCN(
                num_classes=self.num_classes,
                graph_args={'strategy': 'spatial', 'max_hop': 1},
                dropout=0.0,
                in_channels=3,
            ).to(self.device)

            if weights_path is not None:
                self._load_weights(weights_path)
            else:
                safe_print("[FallDetector] ⚠️  Không có weights — dùng random weights (chỉ để test).")
            self.model.eval()

        safe_print(f"[FallDetector] Ready. Threshold: {threshold} | Engine: {'TensorRT 🚀' if self.is_trt else 'PyTorch'}")

    # ── XỬ LÝ TENSORRT (SIÊU TỐC ĐỘ) ──────────────────────────────────────────
    def _load_trt_engine(self, engine_path: str):
        if trt is None:
            raise ImportError("Không tìm thấy thư viện tensorrt! Hãy chạy trên môi trường Jetson có cài sẵn TensorRT.")
            
        safe_print(f"[FallDetector] Đang nạp TensorRT Engine từ: {engine_path}")
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.trt_logger, namespace="")
        
        with open(engine_path, "rb") as f, trt.Runtime(self.trt_logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(
                f"Không thể deserialize TensorRT engine: {engine_path}. "
                "Thường do engine được build cho GPU/TensorRT version khác."
            )

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Không thể tạo TensorRT execution context cho: {engine_path}")

        # Cấp phát bộ nhớ chia sẻ trên VRAM (Zero-copy) bằng PyTorch Pointers
        self.inputs = []
        self.outputs = []
        self.bindings = []

        for i in range(self.engine.num_bindings):
            is_input = self.engine.binding_is_input(i)
            shape = self.engine.get_binding_shape(i)
            trt_dtype = self.engine.get_binding_dtype(i)
            
            # Mặc định TensorRT chuyển đổi I/O về FP32 trừ khi cấu hình khác
            torch_dtype = torch.float16 if trt_dtype == trt.DataType.HALF else torch.float32
            
            # Tạo Tensor rỗng trên GPU làm buffer
            tensor = torch.empty(tuple(shape), dtype=torch_dtype, device=self.device).contiguous()
            self.bindings.append(int(tensor.data_ptr()))

            if is_input:
                self.inputs.append(tensor)
            else:
                self.outputs.append(tensor)
                
        safe_print("[FallDetector] ✓ TensorRT Buffers Allocated (Zero-copy enabled!)")

    # ── XỬ LÝ PYTORCH (CŨ) ────────────────────────────────────────────────────
    def _load_state_dict_flexible(self, state_dict: dict):
        dst_state = self.model.state_dict()
        loaded_keys, skipped_keys, shape_mismatch = 0, 0, 0

        for k, v in state_dict.items():
            if k not in dst_state:
                skipped_keys += 1
                continue
            if dst_state[k].shape != v.shape:
                shape_mismatch += 1
                continue
            dst_state[k] = v
            loaded_keys += 1

        self.model.load_state_dict(dst_state, strict=True)
        safe_print(f"[FallDetector] Weights loaded: {loaded_keys}, skipped: {skipped_keys}, mismatch: {shape_mismatch}")

    def _load_weights(self, weights_path: str):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {weights_path}")

        checkpoint = torch.load(weights_path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint.get('model_state', checkpoint.get('state_dict', checkpoint)))

        fc_weight_key = [k for k in state_dict.keys() if 'fc.weight' in k]
        if fc_weight_key:
            num_classes_ckpt = state_dict[fc_weight_key[0]].shape[0]
            if num_classes_ckpt != self.model.fc.out_features:
                self.model = STGCN(num_classes=num_classes_ckpt, graph_args={"strategy": "spatial", "max_hop": 1}, dropout=0.0, in_channels=3).to(self.device)

        self._load_state_dict_flexible(state_dict)
        safe_print(f"[FallDetector] ✓ Loaded PyTorch weights từ: {weights_path}")


    # ── CORE INFERENCE ────────────────────────────────────────────────────────
    def predict_from_npy(self, npy_path: str) -> dict:
        kpts = np.load(npy_path)
        return self._predict_from_keypoints(kpts)

    def predict_from_keypoints(self, keypoints: np.ndarray) -> dict:
        return self._predict_from_keypoints(keypoints)

    def predict_from_stgcn_input(self, tensor_np: np.ndarray) -> dict:
        tensor_np = np.asarray(tensor_np, dtype=np.float32)
        tensor = torch.from_numpy(tensor_np).to(self.device).contiguous()

        t0 = time.perf_counter()
        if self.is_trt:
            self.inputs[0].copy_(tensor)
            self.context.execute_v2(self.bindings)
            logits = self.outputs[0]
            proba = F.softmax(logits, dim=1)
        else:
            with torch.no_grad():
                proba = self.model.predict_proba(tensor)

        inference_ms = (time.perf_counter() - t0) * 1000
        proba_np = proba.cpu().numpy()[0]
        predicted_class = int(np.argmax(proba_np))
        confidence = float(proba_np[predicted_class])

        return {
            "predicted_class": predicted_class,
            "label": CLASS_NAMES.get(predicted_class, str(predicted_class)),
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES.get(i, str(i)): float(proba_np[i])
                for i in range(len(proba_np))
            },
            "inference_ms": inference_ms,
        }

    @staticmethod
    def aggregate_window_predictions(results: list) -> dict:
        if not results:
            raise ValueError("aggregate_window_predictions requires at least one result.")

        vote_counts = Counter(result["predicted_class"] for result in results)
        mean_probs = {}

        for class_idx, class_name in CLASS_NAMES.items():
            mean_probs[class_idx] = float(np.mean([
                result["probabilities"].get(class_name, 0.0) for result in results
            ]))

        predicted_class = max(
            vote_counts,
            key=lambda class_idx: (vote_counts[class_idx], mean_probs[class_idx]),
        )

        return {
            "predicted_class": int(predicted_class),
            "label": CLASS_NAMES.get(int(predicted_class), str(predicted_class)),
            "confidence": float(mean_probs[predicted_class]),
            "probabilities": {
                CLASS_NAMES.get(class_idx, str(class_idx)): float(mean_probs[class_idx])
                for class_idx in sorted(CLASS_NAMES)
            },
            "num_windows": len(results),
            "votes": {
                CLASS_NAMES.get(class_idx, str(class_idx)): int(vote_counts.get(class_idx, 0))
                for class_idx in sorted(CLASS_NAMES)
            },
        }

    def _predict_from_keypoints(self, keypoints: np.ndarray) -> dict:
        # 1. Input Adjustment
        tensor_np = to_stgcn_input(keypoints, max_frames=self.max_frames)
        return self.predict_from_stgcn_input(tensor_np)

    # ── Sliding window inference ─────────────────────────────────────────────
    def predict_sliding_window(self, keypoints: np.ndarray, window_size: int = None, step: int = 30) -> list:
        if window_size is None:
            window_size = self.max_frames
        window_size = max(1, int(window_size))
        T = keypoints.shape[0]
        results = []

        if T < window_size:
            return results

        for start in range(0, T - window_size + 1, step):
            end = start + window_size
            window = keypoints[start:end]
            result = self._predict_from_keypoints(window)
            result["frame_start"] = start
            result["frame_end"]   = end
            results.append(result)

        return results

    def predict_majority_vote(self, keypoints: np.ndarray, window_size: int = None, step: int = 30, max_windows: int = 3) -> dict:
        if window_size is None:
            window_size = self.max_frames
        window_size = max(1, int(window_size))

        step = max(1, int(step))
        max_windows = max(1, int(max_windows))
        seq_len = int(keypoints.shape[0])

        if seq_len == 0:
            raise ValueError("predict_majority_vote requires at least one frame.")

        if seq_len < window_size:
            raise ValueError(
                f"predict_majority_vote requires at least {window_size} frames, got {seq_len}."
            )

        history_frames = majority_vote_history_frames(window_size, step, max_windows)
        history = keypoints[-history_frames:]
        results = self.predict_sliding_window(history, window_size=window_size, step=step)

        if not results:
            raise RuntimeError("predict_majority_vote could not form a full ST-GCN window.")

        if len(results) > max_windows:
            results = results[-max_windows:]

        aggregated = self.aggregate_window_predictions(results)
        aggregated["window_size"] = int(window_size)
        aggregated["vote_step"] = step
        return aggregated

    # ── Pretty print ─────────────────────────────────────────────────────────
    @staticmethod
    def print_result(result: dict):
        cls, label, conf = result["predicted_class"], result["label"], result["confidence"]
        color = CLASS_COLORS.get(cls, "\033[90m")

        print("\n" + "─" * 45)
        print(f"  Prediction  : {color}{label}{RESET}")
        print(f"  Confidence  : {conf:.2%}")
        for k, v in result["probabilities"].items():
            print(f"  P({k:<7}) : {v:.4f}")
        print(f"  Inference   : {result['inference_ms']:.2f} ms")
        print("─" * 45)

    @staticmethod
    def print_sliding_results(results: list):
        print("\n── Sliding Window Results ──────────────────────")
        print(f"  {'Window':<15} {'Label':<10} {'Conf'}")
        print("  " + "-" * 43)
        for r in results:
            color = CLASS_COLORS.get(r["predicted_class"], "\033[90m")
            window = f"[{r['frame_start']:4d}-{r['frame_end']:4d}]"
            print(f"  {window:<15} {color}{r['label']:<10}{RESET} {r['confidence']:.4f}")

        fall_count = sum(1 for r in results if r["predicted_class"] in (1, 2))
        total = len(results)
        print(f"\n  Non-normal detected in {fall_count}/{total} windows ({fall_count/total:.1%})")
        print("─" * 47)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Fall Detection Inference")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--npy",   type=str, help="Path to keypoints .npy file [T, 17, 3]")
    group.add_argument("--stgcn", type=str, help="Path to preprocessed .npy file [1, 3, T, 18, 1]")

    parser.add_argument("--weights",    type=str,   default=None,  help="Path to model weights .pt/.pth/.engine")
    parser.add_argument("--no-weights", action="store_true",       help="Dùng random weights (chỉ test)")
    parser.add_argument("--device",     type=str,   default=None,  help="cuda / cpu (auto detect nếu không set)")
    parser.add_argument("--threshold",  type=float, default=0.5,   help="Fall confidence threshold (default 0.5)")
    parser.add_argument("--sliding",    action="store_true",       help="Dùng sliding window inference")
    parser.add_argument("--step",       type=int,   default=30,    help="Sliding window step (default 30 frames)")
    parser.add_argument("--frames",     type=int,   default=MAX_FRAMES, help="Number of frames (T) per window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not args.no_weights and args.weights is None:
        print("⚠️  Chưa chỉ định --weights. Thêm --no-weights để test với random weights.")
        exit(1)

    detector = FallDetector(
        weights_path=args.weights if not args.no_weights else None,
        device=args.device,
        threshold=args.threshold,
        max_frames=args.frames,
    )

    if args.stgcn:
        print(f"\n[Mode] Direct STGCN input: {args.stgcn}")
        tensor_np = np.load(args.stgcn).astype(np.float32)
        result = detector.predict_from_stgcn_input(tensor_np)
        FallDetector.print_result(result)

    elif args.npy:
        kpts = np.load(args.npy)
        print(f"\n[Mode] Keypoints .npy: {args.npy}  shape={kpts.shape}")

        if args.sliding:
            print(f"[Mode] Sliding window  step={args.step}")
            results = detector.predict_sliding_window(kpts, step=args.step)
            FallDetector.print_sliding_results(results)
        else:
            result = detector.predict_from_npy(args.npy)
            FallDetector.print_result(result)
