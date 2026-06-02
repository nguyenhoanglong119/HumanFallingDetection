"""
graph.py
--------
Định nghĩa Spatial Graph cho ST-GCN với 18 khớp OpenPose.

Spatial Configuration Partitioning (3 nhóm):
    - Label 0 (Root)        : chính khớp đó
    - Label 1 (Centripetal) : khớp hàng xóm GẦN tâm cơ thể hơn
    - Label 2 (Centrifugal) : khớp hàng xóm XA tâm cơ thể hơn

Tâm cơ thể (root) = neck (joint 1) / mid-hip

OpenPose-18 joint order:
    0: nose        1: neck
    2: r_shoulder  3: r_elbow   4: r_wrist
    5: l_shoulder  6: l_elbow   7: l_wrist
    8: r_hip       9: r_knee   10: r_ankle
   11: l_hip      12: l_knee   13: l_ankle
   14: r_eye      15: l_eye
   16: r_ear      17: l_ear
"""

import numpy as np


# ── Số joints ────────────────────────────────────────────────────────────────
NUM_JOINTS = 18

# ── Danh sách các cạnh xương (bone edges) ────────────────────────────────────
# Mỗi tuple (i, j) = có liên kết xương giữa joint i và joint j
# Chiều i -> j định nghĩa hướng "ra xa tâm" (centrifugal)

EDGES = [
    # Head
    (0, 1),    # nose       -> neck
    (14, 0),   # r_eye      -> nose
    (15, 0),   # l_eye      -> nose
    (16, 14),  # r_ear      -> r_eye
    (17, 15),  # l_ear      -> l_eye

    # Right arm (vai -> khuỷu -> cổ tay)
    (1, 2),    # neck       -> r_shoulder
    (2, 3),    # r_shoulder -> r_elbow
    (3, 4),    # r_elbow    -> r_wrist

    # Left arm
    (1, 5),    # neck       -> l_shoulder
    (5, 6),    # l_shoulder -> l_elbow
    (6, 7),    # l_elbow    -> l_wrist

    # Right leg (hông -> gối -> mắt cá)
    (1, 8),    # neck       -> r_hip      (qua torso)
    (8, 9),    # r_hip      -> r_knee
    (9, 10),   # r_knee     -> r_ankle

    # Left leg
    (1, 11),   # neck       -> l_hip
    (11, 12),  # l_hip      -> l_knee
    (12, 13),  # l_knee     -> l_ankle
]


# ── Graph Class ───────────────────────────────────────────────────────────────

class Graph:
    """
    Xây dựng Adjacency Matrix A cho ST-GCN.

    A có shape [3, V, V]:
        A[0] : Root          (self-loop)
        A[1] : Centripetal   (hướng về tâm)
        A[2] : Centrifugal   (hướng ra ngoài)

    Args:
        strategy    : 'spatial' (Spatial Configuration - mặc định cho ST-GCN)
        max_hop     : khoảng cách tối đa giữa 2 khớp được xét là hàng xóm
        dilation    : bước nhảy khi tính hop distance
    """

    def __init__(self, strategy: str = 'spatial', max_hop: int = 1, dilation: int = 1):
        self.num_joints = NUM_JOINTS
        self.strategy   = strategy
        self.max_hop    = max_hop
        self.dilation   = dilation

        self._build_hop_distance()
        self.A = self._build_adjacency()

    # ── Private methods ───────────────────────────────────────────────────────

    def _build_hop_distance(self):
        """
        Tính hop distance giữa tất cả các cặp joint.
        hop_dist[i][j] = số bước nhảy ngắn nhất từ i đến j trên graph xương.
        """
        V = self.num_joints
        self.hop_dist = np.full((V, V), np.inf)
        np.fill_diagonal(self.hop_dist, 0)

        # Điền cạnh từ EDGES (vô hướng — đi được cả 2 chiều)
        for i, j in EDGES:
            self.hop_dist[i][j] = 1
            self.hop_dist[j][i] = 1

        # Floyd-Warshall để tính shortest path
        for k in range(V):
            for i in range(V):
                for j in range(V):
                    if self.hop_dist[i][k] + self.hop_dist[k][j] < self.hop_dist[i][j]:
                        self.hop_dist[i][j] = self.hop_dist[i][k] + self.hop_dist[k][j]

    def _build_adjacency(self) -> np.ndarray:
        # THÊM DÒNG NÀY VÀO ĐỂ FIX LỖI KHOẢNG TRẮNG TÀNG HÌNH:
        self.strategy = str(self.strategy).strip().lower()
        
        if self.strategy == 'uniform':
            return self._strategy_uniform()
        elif self.strategy == 'distance':
            return self._strategy_distance()
        elif self.strategy == 'spatial':
            return self._strategy_spatial()
        else:
            raise ValueError(f"Strategy không hỗ trợ: {self.strategy}. Chọn: uniform / distance / spatial")

    def _normalize(self, A: np.ndarray) -> np.ndarray:
        """
        Normalize ma trận kề bằng D^{-1/2} A D^{-1/2}.
        Giúp ổn định gradient khi training.
        """
        V = A.shape[-1]
        A_norm = A.copy().astype(np.float32)
        for k in range(A.shape[0]):
            D = A_norm[k].sum(axis=1)            # Degree vector
            with np.errstate(divide='ignore', invalid='ignore'):
                D_inv_sqrt = np.where(D > 0, D ** -0.5, 0)
            D_mat = np.diag(D_inv_sqrt)
            A_norm[k] = D_mat @ A_norm[k] @ D_mat
        return A_norm

    # ── Strategies ────────────────────────────────────────────────────────────

    def _strategy_uniform(self) -> np.ndarray:
        """
        1 partition duy nhất: tất cả hàng xóm trong max_hop đều bằng nhau.
        A shape: [1, V, V]
        """
        A = np.zeros((1, self.num_joints, self.num_joints), dtype=np.float32)
        for i in range(self.num_joints):
            for j in range(self.num_joints):
                if self.hop_dist[i][j] <= self.max_hop * self.dilation:
                    A[0][i][j] = 1
        return self._normalize(A)

    def _strategy_distance(self) -> np.ndarray:
        """
        (max_hop + 1) partitions, mỗi partition = 1 mức hop distance.
        A shape: [max_hop+1, V, V]
        """
        K = self.max_hop + 1
        A = np.zeros((K, self.num_joints, self.num_joints), dtype=np.float32)
        for hop in range(K):
            for i in range(self.num_joints):
                for j in range(self.num_joints):
                    if self.hop_dist[i][j] == hop * self.dilation:
                        A[hop][i][j] = 1
        return self._normalize(A)

    def _strategy_spatial(self) -> np.ndarray:
        """
        ★ Spatial Configuration Partitioning (dùng cho ST-GCN gốc) ★

        3 partitions:
            A[0]: Root        — self-loop (i == j, hop == 0)
            A[1]: Centripetal — hàng xóm GẦN tâm hơn  (hop_dist[center][j] < hop_dist[center][i])
            A[2]: Centrifugal — hàng xóm XA tâm hơn   (hop_dist[center][j] >= hop_dist[center][i])

        Tâm (center) = neck = joint 1.
        A shape: [3, V, V]
        """
        A = np.zeros((3, self.num_joints, self.num_joints), dtype=np.float32)
        center = 1  # neck — trung tâm cơ thể

        for i in range(self.num_joints):
            for j in range(self.num_joints):
                if self.hop_dist[i][j] > self.max_hop * self.dilation:
                    continue  # Quá xa, bỏ qua

                if i == j:
                    # Partition 0: Root (self-loop)
                    A[0][i][j] = 1

                elif self.hop_dist[center][j] < self.hop_dist[center][i]:
                    # Partition 1: Centripetal (j gần tâm hơn i)
                    A[1][i][j] = 1

                else:
                    # Partition 2: Centrifugal (j xa tâm hơn hoặc bằng i)
                    A[2][i][j] = 1

        return self._normalize(A)

    # ── Public interface ──────────────────────────────────────────────────────

    def get_adjacency(self) -> np.ndarray:
        """Trả về adjacency matrix A shape [K, V, V]."""
        return self.A

    def print_summary(self):
        """In thông tin tóm tắt về graph."""
        print("=" * 50)
        print(f"  ST-GCN Graph Summary")
        print("=" * 50)
        print(f"  Joints     : {self.num_joints}")
        print(f"  Edges      : {len(EDGES)}")
        print(f"  Strategy   : {self.strategy}")
        print(f"  Partitions : {self.A.shape[0]}  (A.shape = {self.A.shape})")
        print(f"  Max hop    : {self.max_hop}")
        print()
        print("  Partition breakdown:")
        names = ["Root (self-loop)", "Centripetal (→ tâm)", "Centrifugal (→ ngoài)"]
        for k, name in enumerate(names):
            nnz = int((self.A[k] > 0).sum())
            print(f"    A[{k}] {name:<25}: {nnz:3d} connections")
        print("=" * 50)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    graph = Graph(strategy='spatial', max_hop=1)
    graph.print_summary()

    A = graph.get_adjacency()
    print(f"\nA.shape = {A.shape}  ->  [K=3, V=18, V=18]")
    print(f"A.dtype = {A.dtype}")
    print(f"Non-zero total: {(A > 0).sum()}")

    # Visualize từng partition
    print("\n── A[0] Root (self-loop) ──")
    print(np.round(A[0], 2))

    print("\n── A[1] Centripetal ──")
    print(np.round(A[1], 2))

    print("\n── A[2] Centrifugal ──")
    print(np.round(A[2], 2))

    print(f"\nSanity check — xương trực tiếp (kỳ vọng = 1):")
    print(f"  nose    <-> neck       = {graph.hop_dist[0][1]:.0f}  ✓")
    print(f"  neck    <-> r_shoulder = {graph.hop_dist[1][2]:.0f}  ✓")
    print(f"  neck    <-> r_hip      = {graph.hop_dist[1][8]:.0f}  ✓")
    print(f"  r_hip   <-> r_knee     = {graph.hop_dist[8][9]:.0f}  ✓")
    print(f"  r_knee  <-> r_ankle    = {graph.hop_dist[9][10]:.0f}  ✓")
    print(f"\nSanity check — qua nhiều khớp:")
    print(f"  neck    <-> r_wrist    = {graph.hop_dist[1][4]:.0f}  ✓ kỳ vọng: 3  (neck->shoulder->elbow->wrist)")
    print(f"  r_hip   <-> l_hip      = {graph.hop_dist[8][11]:.0f}  ✓ kỳ vọng: 2  (r_hip->neck->l_hip)")
    print(f"  r_ankle <-> r_shoulder = {graph.hop_dist[10][2]:.0f}  ✓ kỳ vọng: 4  (ankle->knee->hip->neck->shoulder)")
    print(f"  r_ankle <-> l_ankle    = {graph.hop_dist[10][13]:.0f}  ✓ kỳ vọng: 6  (đường dài nhất qua neck)")