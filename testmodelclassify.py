"""
testmodelclassify.py  —  Motif-CNN Graph Compressor
====================================================
Based on: "Motif-based Convolutional Neural Network on Graphs"
          Sankar, Zhang & Chang (ASONAM 2019 / arXiv:1711.05697)

Pipeline
--------
Part 1  Load graph from .edges file
Part 2  Enumerate triangles (the compression motif)
Part 3  Build Motif-Adjacency Tensor  A^M  (Paper §2.3)
Part 4  Build node features
Part 5  Oracle labels  — which triangles reduce bit cost?
Part 6  Motif-CNN model  (Paper Eq. 2 + Eq. 3)
Part 7  Training loop
Part 8  Evaluation
Part 9  Compression report

Usage
-----
    python testmodelclassify.py --edges myfile.edges
    python testmodelclassify.py --edges myfile.edges --epochs 50 --hidden-dim 128
"""

from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score


# =============================================================================
# Part 1: Graph I/O
# =============================================================================
# Load raw edges and build adjacency structures used throughout the pipeline.
# Nodes are remapped to a contiguous 0..N-1 index so we can use matrices.


def read_edges(path: str) -> List[Tuple[int, int]]:
    """Read (u, v) integer pairs from a .edges file."""
    edges: List[Tuple[int, int]] = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if u != v:
                edges.append((u, v))
    return edges


def build_graph(edges: List[Tuple[int, int]]):
    """
    Returns
    -------
    nodes       : sorted list of original node ids
    node_to_idx : original_id -> 0-based matrix index
    N           : number of nodes
    adj         : dict of sets  (original ids, undirected)
    Elist       : list of undirected edges (u < v, original ids)
    """
    all_nodes: set = set()
    for u, v in edges:
        all_nodes.add(u)
        all_nodes.add(v)
    nodes = sorted(all_nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)

    adj: Dict[int, set] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    Elist = [(u, v) for u in nodes for v in sorted(adj[u]) if v > u]
    return nodes, node_to_idx, N, adj, Elist


# =============================================================================
# Part 2: Triangle Enumeration
# =============================================================================
# Triangles are the fundamental motif for compression:
# three mutually connected nodes (u, v, w) can be encoded as a single template
# instead of three separate adjacency-list entries.


def enumerate_triangles(nodes: list, adj: dict) -> List[Tuple[int, int, int]]:
    """Return all triangles (u < v < w, original ids) via intersection walk."""
    triangles: List[Tuple[int, int, int]] = []
    for u in nodes:
        Nu = {x for x in adj[u] if x > u}
        for v in sorted(Nu):
            Nv = {x for x in adj[v] if x > v}
            for w in sorted(Nu & Nv):
                triangles.append((u, v, w))
    return triangles


# =============================================================================
# Part 3: Motif-Adjacency Tensor  (Paper §2.3, Eq. 1–2)
# =============================================================================
# The Motif-Adjacency Tensor A^M encodes HOW OFTEN each node appears as a
# context node for each target node across all motif instances.
#
# For the triangle motif in a homogeneous graph all three vertices are
# structurally symmetric  ⟹  K_M = 1 (single role class).
#
#   A^M[i, j] = #triangles that contain BOTH i (target) and j (context)
#   D^M[i]    = #triangles containing i  (normalisation denominator)
#
# We also keep the plain edge adjacency (the "edge motif") so Motif-CNN
# can combine both signals via attention, matching the (Δ + edge) variant
# that outperformed triangle-only in the paper's experiments.


def build_motif_adjacency(
    triangles: List[Tuple[int, int, int]],
    node_to_idx: dict,
    N: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build A^M and D^M for the triangle motif."""
    A_motif = np.zeros((N, N), dtype=np.float32)
    D_motif = np.zeros(N, dtype=np.float32)

    for u, v, w in triangles:
        ui, vi, wi = node_to_idx[u], node_to_idx[v], node_to_idx[w]
        # Each vertex plays the target role once per triangle.
        # Its two companions are context nodes (same role by symmetry).
        A_motif[ui, vi] += 1.0
        A_motif[ui, wi] += 1.0
        D_motif[ui] += 1.0
        A_motif[vi, ui] += 1.0
        A_motif[vi, wi] += 1.0
        D_motif[vi] += 1.0
        A_motif[wi, ui] += 1.0
        A_motif[wi, vi] += 1.0
        D_motif[wi] += 1.0

    return A_motif, D_motif


def build_edge_adjacency(
    Elist: List[Tuple[int, int]],
    node_to_idx: dict,
    N: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Plain symmetric adjacency matrix and degree vector (edge motif)."""
    A_edge = np.zeros((N, N), dtype=np.float32)
    for u, v in Elist:
        ui, vi = node_to_idx[u], node_to_idx[v]
        A_edge[ui, vi] = 1.0
        A_edge[vi, ui] = 1.0
    D_edge = A_edge.sum(axis=1)
    return A_edge, D_edge


# =============================================================================
# Part 4: Node Features
# =============================================================================
# Motif-CNN needs an initial feature matrix X ∈ R^{N×D}.
# We derive three structural features that are cheap to compute and
# strongly correlated with compression value:
#   1. Normalised degree
#   2. Clustering coefficient  (fraction of neighbours that are mutual)
#   3. Normalised triangle count  (from D^M built above)


def build_node_features(
    nodes: list,
    adj: dict,
    node_to_idx: dict,
    D_motif: np.ndarray,
    N: int,
) -> np.ndarray:
    degrees = np.array([len(adj[n]) for n in nodes], dtype=np.float32)
    max_deg = max(degrees.max(), 1.0)

    # D_motif[i] = #triangles through i  (each triangle contributes 1 per vertex)
    tri_counts = D_motif.copy()
    max_tri = max(tri_counts.max(), 1.0)

    # Local clustering coefficient
    cc = np.zeros(N, dtype=np.float32)
    for i, n in enumerate(nodes):
        d = int(degrees[i])
        if d >= 2:
            cc[i] = tri_counts[i] / (d * (d - 1) / 2.0)
            cc[i] = min(cc[i], 1.0)  # clamp — a node can be in at most C(d,2) triangles

    X = np.stack(
        [
            degrees / max_deg,
            cc,
            tri_counts / max_tri,
        ],
        axis=1,
    ).astype(np.float32)
    return X


# =============================================================================
# Part 5: Oracle Labels
# =============================================================================
# For each triangle we ask: if we encode ONLY this triangle as a template and
# store the rest as a plain adjacency list, do we save bits?
#
#   baseline       = (N + M) * bits_per_id
#   after triangle = 3 * bits_per_id  +  (N_remain + M_remain) * bits_per_id
#
# label = 1  iff  bits_after < bits_baseline
#
# This gives a clean supervised signal for the classifier.


def compute_oracle_labels(
    triangles: List[Tuple[int, int, int]],
    Elist: List[Tuple[int, int]],
    N: int,
    bits_per_id: int,
) -> List[int]:
    Eset = {(min(u, v), max(u, v)) for (u, v) in Elist}
    M = len(Eset)
    baseline = (N + M) * bits_per_id
    labels: List[int] = []

    for u, v, w in triangles:
        covered = {(min(u, v), max(u, v)), (min(u, w), max(u, w)), (min(v, w), max(v, w))}
        E_remain = Eset - covered
        V_remain: set = set()
        for a, b in E_remain:
            V_remain.add(a)
            V_remain.add(b)
        bits_after = 3 * bits_per_id + (len(V_remain) + len(E_remain)) * bits_per_id
        labels.append(1 if bits_after < baseline else 0)

    return labels


# =============================================================================
# Part 6: Motif-CNN Architecture  (Paper Eq. 2 + Eq. 3)
# =============================================================================
#
# One convolutional unit for motif M (Eq. 2):
#
#   H^M = σ( X W^M_0  +  (D^M)^{-1} A^M  X W^M_1 )
#           ─────────────   ──────────────────────────
#           target self-     motif-neighbourhood term
#           transform        (context nodes, normalised)
#
# Multiple motifs are fused per node via scaled-dot-product attention (Eq. 3):
#
#   h(v_i) = Σ_k  α_{k,i} · h^k(v_i)
#   α_{k,i} = softmax_k( z_k^T h^k(v_i) / |z_k| )
#
# We stack three such layers, then classify each triangle by concatenating
# the three node embeddings and passing through an MLP head.


class MotifConvLayer(nn.Module):
    """One Motif-CNN layer operating on K motifs (Paper Eq. 2 + Eq. 3)."""

    def __init__(self, in_dim: int, out_dim: int, n_motifs: int):
        super().__init__()
        self.n_motifs = n_motifs
        # Per-motif weight matrices W^M_0 (self) and W^M_1 (context)
        self.W_self = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_motifs)]
        )
        self.W_context = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_motifs)]
        )
        # Shared attention vectors z_k (one per motif)
        self.attn_vecs = nn.Parameter(torch.randn(n_motifs, out_dim))

    def forward(
        self,
        X: torch.Tensor,  # [N, in_dim]
        A_list: List[torch.Tensor],  # [n_motifs] each [N, N]
        D_list: List[torch.Tensor],  # [n_motifs] each [N]
    ) -> torch.Tensor:  # [N, out_dim]
        H_per_motif: List[torch.Tensor] = []

        for k in range(self.n_motifs):
            A = A_list[k]  # [N, N]
            D = D_list[k]  # [N]

            # (D^M)^{-1} row-normalise
            D_inv = 1.0 / D.clamp(min=1.0)  # [N]
            A_norm = A * D_inv.unsqueeze(1)  # [N, N]

            # Motif convolution (Eq. 2): self-transform + context aggregation
            H_k = F.relu(self.W_self[k](X) + A_norm @ self.W_context[k](X))  # [N, out_dim]
            H_per_motif.append(H_k)

        # Attention fusion (Eq. 3)
        # e_{k,i} = z_k^T h^k(v_i) / |z_k|
        scores = torch.stack(
            [
                (H_per_motif[k] @ self.attn_vecs[k]) / (self.attn_vecs[k].norm() + 1e-8)
                for k in range(self.n_motifs)
            ],
            dim=1,
        )  # [N, n_motifs]
        alpha = torch.softmax(scores, dim=1)  # [N, n_motifs]

        H_out = sum(
            alpha[:, k : k + 1] * H_per_motif[k] for k in range(self.n_motifs)
        )  # [N, out_dim]
        return H_out


class MotifCNNClassifier(nn.Module):
    """
    3-layer Motif-CNN (Fig. 2) + triangle classification head.

    Node pipeline:
        X  →  MotifConvLayer  →  MotifConvLayer  →  MotifConvLayer  →  H

    Triangle head:
        concat(H[u], H[v], H[w])  →  Linear → ReLU → Dropout → Linear → logit
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, n_motifs: int = 2):
        super().__init__()
        self.conv1 = MotifConvLayer(in_dim, hidden_dim, n_motifs)
        self.conv2 = MotifConvLayer(hidden_dim, hidden_dim, n_motifs)
        self.conv3 = MotifConvLayer(hidden_dim, hidden_dim, n_motifs)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def node_embeddings(
        self,
        X: torch.Tensor,
        A_list: List[torch.Tensor],
        D_list: List[torch.Tensor],
    ) -> torch.Tensor:  # [N, hidden_dim]
        H = self.conv1(X, A_list, D_list)
        H = self.conv2(H, A_list, D_list)
        H = self.conv3(H, A_list, D_list)
        return H

    def forward(
        self,
        X: torch.Tensor,
        A_list: List[torch.Tensor],
        D_list: List[torch.Tensor],
        tri_idx: torch.Tensor,  # [B, 3]  node indices
    ) -> torch.Tensor:  # [B]  logits
        H = self.node_embeddings(X, A_list, D_list)
        u_emb = H[tri_idx[:, 0]]  # [B, hidden]
        v_emb = H[tri_idx[:, 1]]
        w_emb = H[tri_idx[:, 2]]
        tri_emb = torch.cat([u_emb, v_emb, w_emb], dim=1)  # [B, 3*hidden]
        return self.head(tri_emb).squeeze(-1)


# =============================================================================
# Part 7: Training Loop
# =============================================================================


def train_model(
    model: nn.Module,
    X_t: torch.Tensor,
    A_list: List[torch.Tensor],
    D_list: List[torch.Tensor],
    tri_idx: torch.Tensor,
    labels_t: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    n = len(labels_t)
    perm = torch.randperm(n)
    split = int(n * (1 - val_split))
    tr_idx, vl_idx = perm[:split], perm[split:]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(X_t, A_list, D_list, tri_idx[tr_idx])
        loss = criterion(logits, labels_t[tr_idx])
        loss.backward()
        opt.step()

        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                vl_logits = model(X_t, A_list, D_list, tri_idx[vl_idx])
                vl_loss = criterion(vl_logits, labels_t[vl_idx])
                vl_probs = torch.sigmoid(vl_logits).numpy()
                vl_true = labels_t[vl_idx].numpy()
                vl_pred = (vl_probs >= 0.5).astype(float)
                vl_acc = (vl_pred == vl_true).mean()
                try:
                    vl_auc = roc_auc_score(vl_true, vl_probs)
                except ValueError:
                    vl_auc = float("nan")
            print(
                f"  epoch={epoch:03d}"
                f"  train_loss={loss.item():.4f}"
                f"  val_loss={vl_loss.item():.4f}"
                f"  val_acc={vl_acc:.4f}"
                f"  val_auc={vl_auc:.4f}"
            )

    return model


# =============================================================================
# Part 8 + 9: Evaluation & Compression Report
# =============================================================================
# We greedily select triangles above the probability threshold in descending
# order, treating each edge as coverable by at most one triangle template.
# The bit saving is then:
#
#   saved = baseline_bits - (3 * |selected| + N_remain + M_remain) * bpi


def compress_and_report(
    model: nn.Module,
    X_t: torch.Tensor,
    A_list: List[torch.Tensor],
    D_list: List[torch.Tensor],
    tri_idx: torch.Tensor,
    triangles: List[Tuple[int, int, int]],
    labels: List[int],
    Elist: List[Tuple[int, int]],
    bits_per_id: int,
    threshold: float = 0.5,
) -> None:
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t, A_list, D_list, tri_idx)).numpy()

    # Evaluation metrics
    preds = (probs >= threshold).astype(int)
    try:
        acc = accuracy_score(labels, preds)
        auc = roc_auc_score(labels, probs)
        print(f"  Accuracy : {acc:.4f}")
        print(f"  AUC      : {auc:.4f}")
    except ValueError as e:
        print(f"  Metrics skipped ({e})")

    # Greedy triangle selection
    Eset = {(min(u, v), max(u, v)) for (u, v) in Elist}
    N_orig = len({v for e in Elist for v in e})
    M_orig = len(Eset)
    baseline_bits = (N_orig + M_orig) * bits_per_id

    scored = sorted(zip(probs.tolist(), triangles), reverse=True)
    selected: List[Tuple[Tuple, float]] = []
    covered_edges: set = set()

    for prob, (u, v, w) in scored:
        if prob < threshold:
            break
        tri_edges = {
            (min(u, v), max(u, v)),
            (min(u, w), max(u, w)),
            (min(v, w), max(v, w)),
        }
        # Only use this triangle if all its edges are still uncovered
        if tri_edges <= (Eset - covered_edges):
            selected.append(((u, v, w), prob))
            covered_edges |= tri_edges

    E_remain = Eset - covered_edges
    V_remain = {v for e in E_remain for v in e}
    compressed_bits = (
        len(selected) * 3 * bits_per_id + (len(V_remain) + len(E_remain)) * bits_per_id
    )
    savings = baseline_bits - compressed_bits
    ratio = compressed_bits / baseline_bits if baseline_bits > 0 else 1.0

    print(f"\n  Baseline bits   : {baseline_bits}")
    print(f"  Compressed bits : {compressed_bits}")
    print(f"  Bit savings     : {savings}  ({(1 - ratio) * 100:.1f}%)")
    print(f"  Triangles used  : {len(selected)}")
    print(f"  Edges covered   : {len(covered_edges)} / {M_orig}")
    print(f"  Residual edges  : {len(E_remain)}")

    print("\n  Top 20 selected triangles (by predicted probability):")
    for (u, v, w), p in selected[:20]:
        print(f"    ({u:>6}, {v:>6}, {w:>6})   p={p:.4f}")

    if savings <= 0:
        print("\n  Note: no bit saving achieved — graph may lack dense triangle clusters.")
        print("  Consider running with more epochs or a lower threshold.")


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Motif-CNN graph compressor")
    parser.add_argument("--edges", type=str, default="data/test.edges")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sep = "=" * 70

    # ------------------------------------------------------------------
    print(sep)
    print("Part 1 — Load graph")
    print(sep)
    edges = read_edges(args.edges)
    nodes, node_to_idx, N, adj, Elist = build_graph(edges)
    M = len(Elist)
    bits_per_id = max(1, math.ceil(math.log2(max(nodes) + 1)))
    print(f"  Nodes        : {N}")
    print(f"  Edges        : {M}")
    print(f"  bits_per_id  : {bits_per_id}")

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 2 — Enumerate triangles")
    print(sep)
    triangles = enumerate_triangles(nodes, adj)
    print(f"  Triangles found : {len(triangles)}")
    if not triangles:
        print("  No triangles — nothing to compress with this motif.")
        return

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 3 — Build Motif-Adjacency Tensor  (Paper §2.3)")
    print(sep)
    # Motif 0 = triangle, Motif 1 = edge
    A_motif, D_motif = build_motif_adjacency(triangles, node_to_idx, N)
    A_edge, D_edge = build_edge_adjacency(Elist, node_to_idx, N)
    A_list = [torch.from_numpy(A_motif), torch.from_numpy(A_edge)]
    D_list = [torch.from_numpy(D_motif), torch.from_numpy(D_edge)]
    density = float((A_motif > 0).sum()) / (N * N)
    print(f"  Triangle motif-adj non-zero entries : {int((A_motif > 0).sum())}")
    print(f"  Triangle motif-adj density          : {density:.4f}")
    print(f"  Avg triangles per node              : {D_motif.mean():.2f}")

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 4 — Build node features")
    print(sep)
    X = build_node_features(nodes, adj, node_to_idx, D_motif, N)
    X_t = torch.from_numpy(X)
    in_dim = X.shape[1]
    print(f"  Feature matrix shape : {X.shape}  (degree, clustering-coeff, tri-count)")

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 5 — Oracle labels")
    print(sep)
    labels = compute_oracle_labels(triangles, Elist, N, bits_per_id)
    n_pos = sum(labels)
    print(f"  Positive (saves bits) : {n_pos} / {len(labels)}")
    print(f"  Class balance         : {n_pos / len(labels):.2%} positive")

    tri_idx_t = torch.tensor(
        [[node_to_idx[u], node_to_idx[v], node_to_idx[w]] for (u, v, w) in triangles],
        dtype=torch.long,
    )
    labels_t = torch.tensor(labels, dtype=torch.float32)

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 6 — Motif-CNN model  (Paper Fig. 2)")
    print(sep)
    model = MotifCNNClassifier(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        n_motifs=2,  # triangle motif  +  edge motif  (Δ + edge variant)
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture : 3 x MotifConvLayer({in_dim} → {args.hidden_dim})")
    print(f"                 + MLP head ({args.hidden_dim * 3} → {args.hidden_dim} → 1)")
    print(f"  Total params : {n_params}")
    print(f"  Motifs used  : triangle (K_M=1)  +  edge  (K_M=1)")

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print(f"Part 7 — Training  ({args.epochs} epochs, lr={args.lr})")
    print(sep)
    model = train_model(
        model,
        X_t,
        A_list,
        D_list,
        tri_idx_t,
        labels_t,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("Part 8 + 9 — Evaluation & Compression Report")
    print(sep)
    compress_and_report(
        model,
        X_t,
        A_list,
        D_list,
        tri_idx_t,
        triangles,
        labels,
        Elist,
        bits_per_id,
        threshold=args.threshold,
    )
    print(sep)


if __name__ == "__main__":
    main()
