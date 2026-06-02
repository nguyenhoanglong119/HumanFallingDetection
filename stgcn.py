"""
stgcn.py
--------
Kiến trúc ST-GCN cho bài toán Fall Detection.

Hierarchy:
    GraphConv    — Spatial Graph Convolution (1 lớp)
    STGCNBlock   — 1 block = GraphConv + Temporal Conv + Residual
    STGCN        — Stack nhiều STGCNBlock + classifier head

Input  : [N, C, T, V, M]  = [batch, 3, T, 18, 1]
Output : [N, num_classes]  = [batch, 3]

Classes (định nghĩa trong config.py):
    0 = normal
    1 = falling
    2 = lying
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from gcn.graph import Graph
from config import MODEL_CONFIG, LABEL_MAP, NUM_CLASSES


# ─────────────────────────────────────────────────────────────────────────────
# 1. GraphConv  —  Spatial Graph Convolution
# ─────────────────────────────────────────────────────────────────────────────

class GraphConv(nn.Module):
    """
    Spatial Graph Convolution — học mối liên hệ giữa các khớp trong 1 frame.

    Công thức:
        f_out = sum_k( A[k] * f_in * W[k] )

    Args:
        in_channels  : số channels đầu vào
        out_channels : số channels đầu ra
        A            : adjacency matrix [K, V, V] từ Graph class
    """

    def __init__(self, in_channels: int, out_channels: int, A: np.ndarray):
        super().__init__()

        self.K = A.shape[0]
        self.V = A.shape[1]

        self.register_buffer('A', torch.tensor(A, dtype=torch.float32))

        self.W = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            for _ in range(self.K)
        ])

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, edge_importance: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [N, C_in, T, V]
            edge_importance: tensor [K, V, V] (nếu None thì dùng A cố định)
        Returns:
            out: [N, C_out, T, V]
        """
        N, C, T, V = x.shape
        out = torch.zeros(N, self.W[0].out_channels, T, V,
                          device=x.device, dtype=x.dtype)

        A_eff = self.A if edge_importance is None else (self.A * edge_importance)
        for k in range(self.K):
            x_k = torch.einsum('nctv,vw->nctw', x, A_eff[k])
            out += self.W[k](x_k)

        return self.bn(out)


# ─────────────────────────────────────────────────────────────────────────────
# 2. STGCNBlock  —  Spatial + Temporal + Residual
# ─────────────────────────────────────────────────────────────────────────────

class STGCNBlock(nn.Module):
    """
    1 Block của ST-GCN = GraphConv (Spatial) + TemporalConv + Residual.

    Luồng:
        x ──► GraphConv ──► ReLU ──► TemporalConv ──► BN ──► (+) ──► ReLU
        │                                                       ▲
        └───────────────── Residual ────────────────────────────┘

    Args:
        in_channels  : channels đầu vào
        out_channels : channels đầu ra
        A            : adjacency matrix [K, V, V]
        kernel_size  : temporal conv kernel (default 9)
        stride       : temporal stride (default 1)
        dropout      : dropout rate
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: np.ndarray,
        kernel_size: int = 9,
        stride: int = 1,
        dropout: float = 0.5,
        use_residual: bool = True,
    ):
        super().__init__()

        padding = ((kernel_size - 1) // 2, 0)

        self.gcn = GraphConv(in_channels, out_channels, A)

        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=(kernel_size, 1),
                stride=(stride, 1),
                padding=padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),      # ← bỏ inplace=True tránh conflict với ReLU
        )

        if not use_residual:
            self.residual = lambda _x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, edge_importance: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [N, C_in, T, V]
            edge_importance: tensor [K, V, V] (nếu None thì dùng A cố định)
        Returns:
            out: [N, C_out, T', V]  với T' = T // stride
        """
        res = self.residual(x)
        x   = self.gcn(x, edge_importance=edge_importance)
        x   = self.tcn(x)
        return self.relu(x + res)


# ─────────────────────────────────────────────────────────────────────────────
# 3. STGCN  —  Full Model
# ─────────────────────────────────────────────────────────────────────────────

class STGCN(nn.Module):
    """
    ST-GCN model cho Fall Detection.

    Architecture:
        Input [N, 3, 30, 18, 1]
            │
            ▼
        Data BN
            │
            ▼
        Block 1-4 :  64ch, stride=1 
        Block 5-7 : 128ch, stride=2  
        Block 8-10: 256ch, stride=2   
            │
            ▼
        Global Average Pool → [N, 256]
            │
            ▼
        FC [256 → num_classes]  (3 classes: normal / falling / lying)
            │
            ▼
        Output [N, 3]  (logits)

    Args:
        num_classes : số class 
        graph_args  : dict truyền vào Graph()
        dropout     : dropout rate
        in_channels : channels input (default 3: x, y, conf)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        graph_args: dict = None,
        dropout: float = MODEL_CONFIG["dropout"],
        in_channels: int = MODEL_CONFIG["in_channels"],
    ):
        super().__init__()

        self.num_classes = num_classes
        self.label_map   = LABEL_MAP

        # ── Build graph ──
        if graph_args is None:
            graph_args = MODEL_CONFIG["graph_args"]
        graph = Graph(**graph_args)
        A = graph.get_adjacency()             # [K, V, V] = [3, 18, 18]

        # ── Input BatchNorm ──
        self.data_bn = nn.BatchNorm1d(in_channels * A.shape[1])  # 3 * 18 = 54

        # ── ST-GCN Blocks ──
        block_config = [
            (in_channels, 64,  1, False),  # Block 1 (paper: residual=False)
            (64,          64,  1, True),   # Block 2
            (64,          64,  1, True),   # Block 3
            (64,          64,  1, True),   # Block 4
            (64,          128, 2, True),   # Block 5  T: 150→75
            (128,         128, 1, True),   # Block 6
            (128,         128, 1, True),   # Block 7
            (128,         256, 2, True),   # Block 8  T: 75→38
            (256,         256, 1, True),   # Block 9
            (256,         256, 1, True),   # Block 10
        ]

        self.blocks = nn.ModuleList([
            STGCNBlock(inc, outc, A, stride=s, dropout=dropout, use_residual=use_res)
            for inc, outc, s, use_res in block_config
        ])

        # ── Edge importance weighting (paper) ──
        # Mỗi block có 1 tensor [K, V, V] học trọng số cho các cạnh trên graph.
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.ones(A.shape, dtype=torch.float32))
            for _ in range(len(self.blocks))
        ])

        # ── Classifier head ──
        self.fc = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, C, T, V, M]  = [batch, 3, 150, 18, 1]
        Returns:
            logits: [N, num_classes]
        """
        N, C, T, V, M = x.shape

        # ── Input BN ──
        x = x.permute(0, 4, 3, 1, 2)
        x = x.contiguous().view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2)
        x = x.contiguous().view(N * M, C, T, V)

        # ── ST-GCN Blocks ──
        for i, block in enumerate(self.blocks):
            x = block(x, edge_importance=self.edge_importance[i])

        # ── Global Average Pool ──
        x = F.adaptive_avg_pool2d(x, 1)      # [N*M, 256, 1, 1]
        x = x.view(N, M, -1)                 # [N, M, 256]
        x = x.mean(dim=1)                    # [N, 256]

        return self.fc(x)                    # [N, num_classes]

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về xác suất softmax. Dùng cho inference."""
        with torch.no_grad():
            return F.softmax(self.forward(x), dim=-1)

    def predict_label(self, x: torch.Tensor) -> list:   # ← fix: list thay vì list[dict]
        """
        Trả về label string và confidence cho mỗi sample.

        Returns:
            list of dict: [{"label": "falling", "confidence": 0.92, "class_id": 1}, ...]
        """
        proba = self.predict_proba(x)
        results = []
        for p in proba:
            class_id   = p.argmax().item()
            confidence = p[class_id].item()
            results.append({
                "class_id":   class_id,
                "label":      self.label_map[class_id],
                "confidence": round(confidence, 4),
                "all_proba":  {self.label_map[i]: round(v.item(), 4)
                               for i, v in enumerate(p)},
            })
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ST-GCN Fall Detection Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device      : {device}")
    print(f"  Num classes : {NUM_CLASSES}")
    print(f"  Label map   : {LABEL_MAP}")

    model = STGCN().to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Total params    : {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    # Forward pass
    x = torch.randn(4, 3, 150, 18, 1).to(device)
    print(f"\n  Input  shape: {tuple(x.shape)}")

    logits = model(x)
    print(f"  Output shape: {tuple(logits.shape)}")

    # predict_label
    print("\n  predict_label() output:")
    results = model.predict_label(x)
    for i, r in enumerate(results):
        print(f"    Sample {i}: [{r['class_id']}] {r['label']:<10} conf={r['confidence']:.4f}")
        print(f"             all: {r['all_proba']}")

    print("\n  ✓ All checks passed!")
    print("=" * 60)