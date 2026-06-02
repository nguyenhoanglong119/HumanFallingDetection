"""
train.py
--------
Train ST-GCN Fall Detection từ args.yaml.

Usage:
    python3 train.py                          # dùng args.yaml mặc định
    python3 train.py --cfg args.yaml          # chỉ định file config
    python3 train.py --cfg args.yaml --resume # tiếp tục từ last.pt
    python3 train.py --cfg args.yaml --eval   # chỉ evaluate
"""

import sys
import math
import random
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.cuda.amp as amp
import yaml
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)

sys.path.insert(0, str(Path(__file__).parent))
from gcn import STGCN


# ─────────────────────────────────────────────────────────────────────────────
# Flexible weight loading (khớp key + khớp shape)
# ─────────────────────────────────────────────────────────────────────────────
def load_state_dict_flexible(model: torch.nn.Module, state_dict: dict):
    dst_state = model.state_dict()

    loaded_keys = 0
    skipped_keys = 0
    shape_mismatch = 0

    for k, v in state_dict.items():
        if k not in dst_state:
            skipped_keys += 1
            continue
        if dst_state[k].shape != v.shape:
            shape_mismatch += 1
            continue
        dst_state[k] = v
        loaded_keys += 1

    model.load_state_dict(dst_state, strict=True)
    return {
        "loaded_keys": loaded_keys,
        "skipped_keys": skipped_keys,
        "shape_mismatch": shape_mismatch,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Load config
# ─────────────────────────────────────────────────────────────────────────────

def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class FallDataset(Dataset):
    def __init__(self, records: list, aug_cfg: dict = None, augment: bool = False):
        self.records = records
        self.aug     = aug_cfg or {}
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records[idx]
        x   = np.load(row["stgcn_path"]).squeeze(0)   # [3, 150, 18, 1]

        if self.augment:
            x = self._augment(x)

        return torch.tensor(x, dtype=torch.float32), int(row["label"])

    def _augment(self, x: np.ndarray) -> np.ndarray:
        # 1. Horizontal flip
        if random.random() < self.aug.get("fliplr", 0.5):
            x = self._hflip(x)

        # 2. Random rotation
        if random.random() < self.aug.get("rotation", 0.3):
            deg = self.aug.get("rotation_degree", 15.0)
            angle = random.uniform(-deg, deg)
            x = self._rotate(x, angle)

        # 3. Random scale
        if random.random() < self.aug.get("scale", 0.3):
            lo, hi = self.aug.get("scale_range", [0.8, 1.2])
            s = random.uniform(lo, hi)
            x = x.copy()
            x[:2] *= s

        # 4. Temporal crop
        if random.random() < self.aug.get("temporal_crop", 0.5):
            x = self._temporal_crop(x)

        # 5. Gaussian noise trên x, y
        if random.random() < self.aug.get("add_noise", 0.3):
            std = self.aug.get("noise_std", 0.005)
            x = x.copy()
            x[:2] += np.random.normal(0, std, x[:2].shape).astype(np.float32)

        # 6. Joint dropout — giả lập bị che khuất
        if random.random() < self.aug.get("joint_dropout", 0.1):
            x = self._joint_dropout(x)

        return x

    def _hflip(self, x):
        flip_pairs = [
            (2, 5), (3, 6), (4, 7),
            (8, 11), (9, 12), (10, 13),
            (14, 15), (16, 17),
        ]
        x = x.copy()
        for l, r in flip_pairs:
            x[:, :, l, :], x[:, :, r, :] = (
                x[:, :, r, :].copy(), x[:, :, l, :].copy()
            )
        x[0] = -x[0]
        return x

    def _rotate(self, x, angle_deg):
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        x = x.copy()
        px, py = x[0].copy(), x[1].copy()
        x[0] = cos_a * px - sin_a * py
        x[1] = sin_a * px + cos_a * py
        return x

    def _temporal_crop(self, x):
        T    = x.shape[1]
        ratio = self.aug.get("temporal_crop_ratio", 0.7)
        crop_len = random.randint(int(T * ratio), T)
        start    = random.randint(0, T - crop_len)
        cropped  = x[:, start:start + crop_len, :, :]
        if crop_len < T:
            pad = np.zeros((x.shape[0], T - crop_len, x.shape[2], 1),
                           dtype=np.float32)
            cropped = np.concatenate([cropped, pad], axis=1)
        return cropped

    def _joint_dropout(self, x):
        x = x.copy()
        V = x.shape[2]
        joint = random.randint(0, V - 1)
        x[:, :, joint, :] = 0.0
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_records(dataset_dir: str) -> list:
    csv_path = Path(dataset_dir) / "labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {csv_path}\n"
            f"Chạy trước: python3 train_prepare.py"
        )
    df = pd.read_csv(csv_path)
    # Fix path nếu cần (dataset_dir khác với lúc tạo)
    stgcn_dir = Path(dataset_dir) / "stgcn"
    records = []
    for _, row in df.iterrows():
        p = stgcn_dir / (Path(row["stgcn_path"]).name)
        if p.exists():
            row = row.to_dict()
            row["stgcn_path"] = str(p)
            records.append(row)
        elif Path(row["stgcn_path"]).exists():
            records.append(row.to_dict())
    print(f"  Loaded  : {len(records)} / {len(df)} samples")
    print(f"  FALL    : {sum(r['label']==1 for r in records)}")
    print(f"  NORMAL  : {sum(r['label']==0 for r in records)}")
    print(f"  Loaded  : {len(records)} / {len(df)} samples")
    print(f"  NORMAL (0): {sum(r['label']==0 for r in records)} samples (Mỗi sample 30 frames)")
    print(f"  FALL   (1): {sum(r['label']==1 for r in records)} samples (Mỗi sample 30 frames)")
    print(f"  LYING  (2): {sum(r['label']==2 for r in records)} samples (Mỗi sample 30 frames)")
    return records


def make_sampler(records):
    labels  = [r["label"] for r in records]
    counts  = np.bincount(labels)
    weights = 1.0 / counts[np.array(labels)]
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float32),
        num_samples=len(records),
        replacement=True,
    )


def evaluate(model, loader, criterion, device, label_names):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if x.dim() == 4:
                x = x.unsqueeze(-1)
            logits = model(x)
            loss   = criterion(logits, y)
            total_loss += loss.item() * len(y)
            preds       = logits.argmax(dim=1)
            correct    += (preds == y).sum().item()
            total      += len(y)
            all_preds  .extend(preds.cpu().numpy())
            all_labels .extend(y.cpu().numpy())

    return {
        "loss":      total_loss / total,
        "accuracy":  correct / total,
        "f1":        f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "precision": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall":    recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "preds":     all_preds,
        "labels":    all_labels,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pretrained loader
# ─────────────────────────────────────────────────────────────────────────────

def load_pretrained(model: nn.Module, weights_path: str, device):
    """
    Load pretrained backbone (blocks 1-9 + data_bn), bỏ FC layer.

    Hỗ trợ 2 format:
      - Checkpoint của mình (có key 'model_state')
      - MMAction2 checkpoint (có key 'state_dict')
    """
    print(f"  Loading pretrained: {weights_path}")
    ckpt = torch.load(weights_path, map_location=device)

    # Lấy state dict từ checkpoint
    if "model_state" in ckpt:
        src_state = ckpt["model_state"]
    elif "state_dict" in ckpt:
        src_state = ckpt["state_dict"]
        # MMAction2 thêm prefix 'backbone.' hoặc 'cls_head.'
        src_state = {
            k.replace("backbone.", "").replace("cls_head.", ""): v
            for k, v in src_state.items()
        }
    else:
        src_state = ckpt

    dst_state = model.state_dict()
    loaded, skipped = [], []

    for name, param in src_state.items():
        if name not in dst_state:
            skipped.append(f"  ✗ Not in model : {name}")
            continue
        if dst_state[name].shape != param.shape:
            skipped.append(f"  ✗ Shape mismatch: {name} "
                           f"{param.shape} vs {dst_state[name].shape}")
            continue
        dst_state[name].copy_(param)
        loaded.append(name)

    model.load_state_dict(dst_state)
    print(f"  ✓ Loaded  : {len(loaded)} layers")
    if skipped:
        print(f"  ✗ Skipped : {len(skipped)} layers (FC layer bị skip là bình thường)")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: dict):
    # ── Setup ──
    tcfg  = cfg["train"]
    dcfg  = cfg["data"]
    mcfg  = cfg["model"]
    scfg  = cfg["save"]
    acfg  = cfg.get("augment", {})
    ecfg  = cfg.get("eval", {})

    set_seed(tcfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Save dir ──
    save_dir = Path(scfg["save_dir"]) / scfg["exp_name"]
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  ST-GCN Training — {scfg['exp_name']}")
    print(f"{'='*55}")
    print(f"  Device     : {device}")
    print(f"  Epochs     : {tcfg['epochs']}")
    print(f"  Batch size : {tcfg['batch_size']}")
    print(f"  LR         : {tcfg['lr']}")
    print(f"  AMP        : {tcfg.get('use_amp', True)}")
    print(f"  Save dir   : {save_dir}")
    print(f"{'='*55}\n")

    # ── Data ──
    records = load_records(dcfg["dataset_dir"])
    labels  = [r["label"] for r in records]

    train_rec, val_rec = train_test_split(
        records, test_size=dcfg.get("val_split", 0.2),
        stratify=labels, random_state=tcfg.get("seed", 42)
    )
    print(f"\n  Train : {len(train_rec)}  |  Val : {len(val_rec)}\n")

    train_ds = FallDataset(train_rec, aug_cfg=acfg, augment=True)
    val_ds   = FallDataset(val_rec,   aug_cfg=acfg, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"],
        sampler=make_sampler(train_rec),
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"],
        shuffle=False, num_workers=4, pin_memory=True,
    )

    # ── Model ──
    # Dùng label names theo num_classes để report/CM đúng cho cả 2/3 lớp.
    label_map = {0: "normal", 1: "falling", 2: "lying"}
    label_names = [label_map.get(i, str(i)) for i in range(mcfg["num_classes"])]

    model = STGCN(
        num_classes=mcfg["num_classes"],
        graph_args=mcfg["graph_args"],
        dropout=mcfg["dropout"],
        in_channels=mcfg["in_channels"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params : {total_params:,}\n")

    # ── Load pretrained backbone ──
    pretrained_path = mcfg.get("pretrained", None)
    if pretrained_path and Path(pretrained_path).exists():
        model = load_pretrained(model, pretrained_path, device)
        # Freeze backbone nếu muốn chỉ fine-tune FC
        if mcfg.get("freeze_backbone", False):
            for name, param in model.named_parameters():
                if not name.startswith("fc"):
                    param.requires_grad = False
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Freeze backbone — chỉ train FC: {trainable:,} params")
    elif pretrained_path:
        print(f"  ⚠ Pretrained không tìm thấy: {pretrained_path}")
        print(f"     Chạy: python3 download_pretrained.py")
        print(f"     → Train từ đầu\n")

    # ── Loss — weighted cho class imbalance ──
    counts       = np.bincount(labels)
    class_weights = torch.tensor(1.0 / counts, dtype=torch.float32).to(device)
    criterion    = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer ──
    opt_name = tcfg.get("optimizer", "AdamW")
    if opt_name == "SGD":
        optimizer = optim.SGD(
            model.parameters(), lr=tcfg["lr"],
            momentum=tcfg.get("momentum", 0.937),
            weight_decay=tcfg.get("weight_decay", 0.0005),
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=tcfg["lr"],
            weight_decay=tcfg.get("weight_decay", 0.0005),
        )

    # ── Scheduler ──
    warmup_epochs = tcfg.get("warmup_epochs", 5)
    total_epochs  = tcfg["epochs"]

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs   # linear warmup
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))  # cosine decay

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── AMP ──
    use_amp = tcfg.get("use_amp", True) and device.type == "cuda"
    scaler  = amp.GradScaler(enabled=use_amp)

    # ── Resume ──
    start_epoch  = 0
    best_val_f1  = 0.0
    best_val_acc = 0.0

    last_pt = save_dir / "last.pt"
    if last_pt.exists() and args.resume:
        ckpt        = torch.load(last_pt, map_location=device)
        # Kiến trúc có thể thay đổi giữa các lần training (vd ST-GCN blocks/edge importance),
        # nên cố load flexible để không crash hoàn toàn.
        try:
            model.load_state_dict(ckpt["model_state"])
        except RuntimeError as e:
            print(f"  ⚠ Resume weight load strict thất bại: {e}")
            info = load_state_dict_flexible(model, ckpt["model_state"])
            print(f"  Flex load model_state: {info}")

        resume_optimizer_ok = True
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        except Exception as e:
            print(f"  ⚠ Resume optimizer load thất bại (bỏ qua optimizer resume): {e}")
            # Không resume optimizer để tránh lỗi param group
            resume_optimizer_ok = False

        if resume_optimizer_ok:
            start_epoch = ckpt["epoch"] + 1
            best_val_f1 = ckpt.get("best_val_f1", 0.0)
            best_val_acc = ckpt.get("best_val_acc", 0.0)
        else:
            start_epoch = 0
            best_val_f1 = 0.0
            best_val_acc = 0.0
        print(f"  Resumed từ epoch {start_epoch}\n")

    # ── Training loop ──
    log_interval = scfg.get("log_interval", 10)
    val_every    = scfg.get("val_every", 5)

    for epoch in range(start_epoch, total_epochs):
        model.train()
        t0 = time.time()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            if x.dim() == 4:
                x = x.unsqueeze(-1)

            optimizer.zero_grad()
            with amp.autocast(enabled=use_amp):
                logits = model(x)
                loss   = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss    += loss.item() * len(y)
            preds          = logits.argmax(dim=1)
            train_correct += (preds == y).sum().item()
            train_total   += len(y)

            if (batch_idx + 1) % log_interval == 0:
                print(f"  Epoch {epoch+1} [{batch_idx+1}/{len(train_loader)}] "
                      f"loss={loss.item():.4f}")

        scheduler.step()
        train_loss /= train_total
        train_acc   = train_correct / train_total
        lr_now      = optimizer.param_groups[0]["lr"]
        elapsed     = time.time() - t0

        # ── Validation ──
        if (epoch + 1) % val_every == 0 or epoch == total_epochs - 1:
            val_result = evaluate(model, val_loader, criterion, device, label_names)

            print(f"\n[Epoch {epoch+1:3d}/{total_epochs}]  "
                  f"train loss={train_loss:.4f} acc={train_acc*100:.1f}%  |  "
                  f"val loss={val_result['loss']:.4f} acc={val_result['accuracy']*100:.1f}%  "
                  f"F1={val_result['f1']:.3f}  "
                  f"P={val_result['precision']:.3f}  R={val_result['recall']:.3f}  |  "
                  f"lr={lr_now:.6f}  {elapsed:.1f}s")

            # Save best theo macro-F1 (ổn định hơn khi nhiều lớp / lệch lớp)
            if val_result["f1"] > best_val_f1:
                best_val_f1  = val_result["f1"]
                best_val_acc = val_result["accuracy"]
                torch.save({
                    "epoch":          epoch,
                    "model_state":    model.state_dict(),
                    "best_val_f1":    best_val_f1,
                    "best_val_acc":   best_val_acc,
                    "label_map":      label_map,
                    "cfg":            cfg,
                }, save_dir / "best.pt")
                print(f"  ★ Best saved! F1={best_val_f1:.3f}  acc={best_val_acc*100:.1f}%")
        else:
            print(f"[Epoch {epoch+1:3d}/{total_epochs}]  "
                  f"train loss={train_loss:.4f} acc={train_acc*100:.1f}%  |  "
                  f"lr={lr_now:.6f}  {elapsed:.1f}s")

        # Save last
        torch.save({
            "epoch":          epoch,
            "model_state":    model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_f1":    best_val_f1,
        }, save_dir / "last.pt")

    # ── Final evaluation ──
    print(f"\n{'='*55}")
    print(f"  Final Evaluation")
    print(f"{'='*55}")
    ckpt = torch.load(save_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    result = evaluate(model, val_loader, criterion, device, label_names)

    print(classification_report(
        result["labels"], result["preds"],
        target_names=label_names, digits=4,
    ))
    cm = confusion_matrix(result["labels"], result["preds"], labels=list(range(len(label_names))))
    print("Confusion Matrix:")
    header = " " * 14 + " ".join([f"Pred {n.upper():>7}" for n in label_names])
    print(header)
    for i, name in enumerate(label_names):
        row = " ".join([f"{cm[i][j]:10d}" for j in range(len(label_names))])
        print(f"  True {name.upper():<7} {row}")
    print(f"\n  Best macro-F1 : {best_val_f1:.4f}")
    print(f"  Best Accuracy: {best_val_acc*100:.1f}%")
    print(f"  Weights      : {save_dir}/best.pt")
    print(f"{'='*55}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Eval only
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Eval only (Đã sửa để chỉ test trên tập VAL)
# ─────────────────────────────────────────────────────────────────────────────

def eval_only(cfg: dict, weights_path: str):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load toàn bộ data và tách đúng tập Val ra (Giữ nguyên seed=42 để khớp với lúc Train)
    records = load_records(cfg["data"]["dataset_dir"])
    labels  = [r["label"] for r in records]
    
    _, val_rec = train_test_split(
        records, test_size=cfg["data"].get("val_split", 0.2),
        stratify=labels, random_state=cfg["train"].get("seed", 42)
    )
    
    print(f"\n🎯 Đang đánh giá độc lập trên tập Validation: {len(val_rec)} samples...")

    mcfg    = cfg["model"]

    # 2. Đưa đúng val_rec vào DataLoader
    dataset = FallDataset(val_rec, augment=False)
    loader  = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False)

    model = STGCN(
        num_classes=mcfg["num_classes"],
        graph_args=mcfg["graph_args"],
        dropout=mcfg["dropout"],
        in_channels=mcfg["in_channels"],
    ).to(device)

    # 3. Load weights
    ckpt = torch.load(weights_path, map_location=device)
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError as e:
        print(f"  ⚠ Eval load strict thất bại: {e}")
        info = load_state_dict_flexible(model, ckpt["model_state"])
        print(f"  Flex load model_state: {info}")
    print(f"  Loaded: {weights_path}  (epoch {ckpt.get('epoch', '?')})")

    label_map = {0: "normal", 1: "falling", 2: "lying"}
    label_names = [label_map.get(i, str(i)) for i in range(mcfg["num_classes"])]
    criterion   = nn.CrossEntropyLoss()
    
    # 4. Chạy Evaluate
    result = evaluate(model, loader, criterion, device, label_names)

    # 5. In kết quả Text
    print(f"\n{'='*40}")
    print(f"  KẾT QUẢ TRÊN TẬP VALIDATION ({len(val_rec)} samples)")
    print(f"{'='*40}")
    print(f"  Accuracy : {result['accuracy']*100:.1f}%")
    print(f"  F1-Macro : {result['f1']:.4f}")
    print(f"  Precision: {result['precision']:.4f}")
    print(f"  Recall   : {result['recall']:.4f}\n")
    
    print(classification_report(
        result["labels"], result["preds"],
        target_names=label_names, digits=4,
    ))

    # 6. Vẽ Confusion Matrix và lưu ảnh
    cm = confusion_matrix(result["labels"], result["preds"], labels=list(range(len(label_names))))
    print("\nConfusion Matrix (Text):")
    header = " " * 14 + " ".join([f"Pred {n.upper():>7}" for n in label_names])
    print(header)
    for i, name in enumerate(label_names):
        row = " ".join([f"{cm[i][j]:10d}" for j in range(len(label_names))])
        print(f"  True {name.upper():<7} {row}")

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_names, yticklabels=label_names)
    plt.title(f'Confusion Matrix (Validation Set - {len(val_rec)} samples)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    save_path = "confusion_matrix_val.png"
    plt.savefig(save_path, dpi=300)
    print(f"\n✅ Đã lưu ảnh ma trận nhầm lẫn tại: {save_path}")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, classes, save_path='confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Fall Detection ST-GCN')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ Đã lưu ma trận nhầm lẫn tại: {save_path}")
    plt.show()

# Trong hàm train, sau khi có result từ Final Evaluation:
# plot_confusion_matrix(result["labels"], result["preds"], label_names)

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",    type=str, default="args.yaml", help="Path to config file")
    parser.add_argument("--resume", action="store_true",           help="Resume từ last.pt")
    parser.add_argument("--eval",   type=str, default=None,        help="/home/asilla/STGCN/checkpoints/le2i_v1_2_newstgcn_newdataset1/best.pt")
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)

    if args.eval:
        eval_only(cfg, args.eval)
    else:
        train(cfg)