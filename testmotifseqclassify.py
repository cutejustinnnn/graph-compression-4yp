"""
testmotifseqclassify.py  —  Sequence-style Deep Learning for Graph Motif Compression
====================================================================================
Inspired by: "A survey on deep learning in DNA/RNA motif mining"
             He, Shen, Zhang, Wang & Huang (Briefings in Bioinformatics, 2021)

Key reinterpretation (graph ↔ sequence):
─────────────────────────────────────────────────────────────
  DNA concept              │  Graph equivalent
  ─────────────────────────────────────────────────────────
  Sequence window          │  h-hop enclosing subgraph
  Nucleotide (A/C/G/T)     │  Node feature vector
  One-hot encoding         │  Degree, clustering, role, distance
  k-mer embedding          │  GNN message-passing enrichment
  CNN filter scan          │  1D conv over BFS-ordered node sequence
  BiLSTM long-range        │  BiGRU over node sequence
  Motif binding score      │  Triangle compression-value probability
─────────────────────────────────────────────────────────────

Four architectures (Table 2 analog):
  GraphBind    DeepBind analog    1× Conv1d + global pool + FC
  GraphSEA     DeepSEA analog     3× Conv1d + pool + FC
  GraphQ       DanQ analog        Conv1d + MaxPool + BiGRU + FC
  HybridGraph  BiRen analog       GNN-round + Conv1d + BiGRU + FC

All four are trained then compared (like deepRAM in the survey).
The best model drives the final compression report.

Usage
─────
    python testmotifseqclassify.py --edges myfile.edges
    python testmotifseqclassify.py --edges myfile.edges --hops 2 --epochs 40
"""

from __future__ import annotations

import argparse
import math
import random
from collections import deque, defaultdict
from itertools import permutations
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

# ─────────────────────────────────────────────────────────────────────────────
# Encoding constants — mirror DNA motif-mining design choices:
#   MAX_LEN  ↔  sequence window length (e.g. 101 bp in DeepBind)
#   MAX_DIST ↔  distinguishable distance bins (positions in PWM)
#   FEAT_DIM ↔  input channels per position (4 for ACGT; 17 here)
# ─────────────────────────────────────────────────────────────────────────────
MAX_LEN = 32
MAX_DIST = 3
FEAT_DIM = 2 + 3 + 3 * (MAX_DIST + 1)  # deg + cc + is_motif(3) + dist(3×4) = 17


# =============================================================================
# Part 1: Graph I/O
# =============================================================================


def load_graph(path: str) -> nx.Graph:
    G = nx.Graph()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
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
                G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def get_elist(G: nx.Graph) -> List[Tuple[int, int]]:
    return [(u, v) for u, v in G.edges() if u < v]


# =============================================================================
# Part 2: Triangle Enumeration
# =============================================================================


def enumerate_triangles(G: nx.Graph) -> List[Tuple[int, int, int]]:
    triangles: List[Tuple[int, int, int]] = []
    for u in sorted(G.nodes()):
        Nu = {x for x in G.neighbors(u) if x > u}
        for v in sorted(Nu):
            Nv = {x for x in G.neighbors(v) if x > v}
            for w in sorted(Nu & Nv):
                triangles.append((u, v, w))
    return triangles


# =============================================================================
# Part 3: Subgraph-to-Sequence Encoding
# =============================================================================
# KEY BRIDGE from the DNA paper to graphs:
#
#   A DNA sequence of length L is encoded as a matrix [L × 4].
#   We encode an h-hop subgraph as a matrix [MAX_LEN × FEAT_DIM].
#
#   Nodes are ordered by BFS from the motif vertices — this gives a
#   canonical "5' to 3'" traversal of the local graph neighbourhood.
#   Each node's feature vector acts as a "nucleotide channel vector".
#
#   Conv1d filters then slide along this node sequence, detecting
#   structural patterns (e.g. dense cliques, star centres) in the
#   same way DeepBind filters detect ACGT binding motifs in DNA.


def extract_subgraph(G: nx.Graph, centers: list, hops: int) -> nx.Graph:
    """h-hop enclosing subgraph — the sequence window around a motif candidate."""
    visited = set(centers)
    frontier = set(centers)
    for _ in range(hops):
        nxt: set = set()
        for u in frontier:
            nxt.update(G.neighbors(u))
        nxt -= visited
        visited.update(nxt)
        frontier = nxt
    return G.subgraph(visited).copy()


def encode_subgraph(
    G_sub: nx.Graph,
    motif_vertices: list,
    max_len: int = MAX_LEN,
    max_dist: int = MAX_DIST,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode a subgraph as a fixed-length node sequence.

    Returns
    -------
    X    : [max_len, FEAT_DIM]  — the node feature "sequence" (model input)
    A    : [max_len, max_len]   — padded adjacency (used by HybridGraph GNN round)
    mask : [max_len]            — 1 for real nodes, 0 for padding
    """
    # BFS ordering from motif vertices → canonical sequence
    visited: list = []
    seen: set = set()
    for v in motif_vertices:
        if v in G_sub and v not in seen:
            visited.append(v)
            seen.add(v)
    queue = deque([v for v in motif_vertices if v in G_sub])
    while queue and len(visited) < max_len:
        v = queue.popleft()
        for nb in G_sub.neighbors(v):
            if nb not in seen and len(visited) < max_len:
                visited.append(nb)
                seen.add(nb)
                queue.append(nb)
    visited = visited[:max_len]
    pos_of = {v: i for i, v in enumerate(visited)}

    # BFS distances from each motif vertex
    dist_maps = []
    for mv in motif_vertices:
        if mv in G_sub:
            dist_maps.append(nx.single_source_shortest_path_length(G_sub, mv))
        else:
            dist_maps.append({})

    degs = dict(G_sub.degree())
    avg_deg = max(sum(degs.values()) / max(len(degs), 1), 1.0)

    X = np.zeros((max_len, FEAT_DIM), dtype=np.float32)
    A = np.zeros((max_len, max_len), dtype=np.float32)
    mask = np.zeros(max_len, dtype=np.float32)

    for i, v in enumerate(visited):
        f: list = []
        f.append(float(degs.get(v, 0)) / (avg_deg * 2))  # normalised degree
        f.append(nx.clustering(G_sub, v))  # clustering coeff
        for mv in motif_vertices:  # is-motif-vertex (3 channels)
            f.append(1.0 if v == mv else 0.0)
        for dm in dist_maps:  # BFS distance one-hot (3×4)
            d = min(int(dm.get(v, max_dist + 1)), max_dist)
            oh = [0.0] * (max_dist + 1)
            oh[d] = 1.0
            f.extend(oh)
        X[i] = f
        mask[i] = 1.0

    for u, v in G_sub.edges():
        if u in pos_of and v in pos_of:
            A[pos_of[u], pos_of[v]] = 1.0
            A[pos_of[v], pos_of[u]] = 1.0

    return X, A, mask


# =============================================================================
# Part 4: Oracle Labels, Samples & Dataset
# =============================================================================


def oracle_label(
    tri: Tuple[int, int, int],
    Elist: List[Tuple[int, int]],
    N: int,
    bpi: int,
) -> int:
    """1 if encoding this triangle as a template saves bits vs. baseline adj-list."""
    Eset = {(min(u, v), max(u, v)) for u, v in Elist}
    M = len(Eset)
    base = (N + M) * bpi
    cov = {
        (min(tri[0], tri[1]), max(tri[0], tri[1])),
        (min(tri[0], tri[2]), max(tri[0], tri[2])),
        (min(tri[1], tri[2]), max(tri[1], tri[2])),
    }
    E_rem = Eset - cov
    V_rem = {v for e in E_rem for v in e}
    cost = 3 * bpi + (len(V_rem) + len(E_rem)) * bpi
    return 1 if cost < base else 0


def make_samples(
    G: nx.Graph,
    triangles: List[Tuple[int, int, int]],
    Elist: List[Tuple[int, int]],
    N: int,
    bpi: int,
    max_pos: int = 100,
    augment: bool = True,
    seed: int = 42,
) -> List[Tuple[Tuple[int, int, int], int]]:
    """
    Build labelled samples.

    Positive (label=1): triangles that save bits (oracle), optionally augmented
    with all 6 permutations — analogous to k-mer augmentation in DNA models
    (same structural pattern, different canonical ordering of nodes).

    Negative (label=0): oracle-0 triangles + random non-triangle triples.
    """
    rng = random.Random(seed)
    tri_set = {frozenset(t) for t in triangles}

    positives: list = []
    negatives: list = []

    for tri in triangles:
        lbl = oracle_label(tri, Elist, N, bpi)
        if lbl == 1:
            if augment:
                for perm in permutations(tri):
                    positives.append((tuple(perm), 1))
                    if len(positives) >= max_pos:
                        break
            else:
                positives.append((tri, 1))
        else:
            negatives.append((tri, 0))
        if len(positives) >= max_pos:
            break

    # pad negatives with random non-triangles to balance classes
    nodes = list(G.nodes())
    extra_neg = max(0, len(positives) - len(negatives))
    attempts = 0
    while extra_neg > 0 and attempts < extra_neg * 20:
        attempts += 1
        cand = tuple(rng.sample(nodes, 3))
        if frozenset(cand) not in tri_set:
            negatives.append((cand, 0))
            extra_neg -= 1

    samples = positives + negatives
    rng.shuffle(samples)
    return samples


class MotifSeqDataset(Dataset):
    """
    Each sample is an h-hop enclosing subgraph encoded as a fixed-length
    node sequence — the graph equivalent of a DNA sequence window.
    """

    def __init__(self, G: nx.Graph, samples: list, hops: int = 1):
        self.G = G
        self.samples = samples
        self.hops = hops

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        tri, label = self.samples[idx]
        G_sub = extract_subgraph(self.G, list(tri), self.hops)
        X, A, mask = encode_subgraph(G_sub, list(tri))
        return {
            "X": torch.from_numpy(X),
            "A": torch.from_numpy(A),
            "mask": torch.from_numpy(mask),
            "y": torch.tensor(float(label), dtype=torch.float32),
            "tri": tri,
        }


# =============================================================================
# Part 5: Four Architectures
# =============================================================================
# ┌──────────────┬──────────────────────────────────────────────────────────┐
# │ GraphBind    │ DeepBind analog: single Conv1d scans the node sequence   │
# │              │ exactly as DeepBind scans a DNA window with one filter   │
# │              │ bank.  Simple and fast — the baseline architecture.      │
# ├──────────────┼──────────────────────────────────────────────────────────┤
# │ GraphSEA     │ DeepSEA analog: 3 stacked Conv1d layers.  Layer 1       │
# │              │ detects local 3-node patterns; deeper layers combine     │
# │              │ them into global subgraph representations.               │
# ├──────────────┼──────────────────────────────────────────────────────────┤
# │ GraphQ       │ DanQ analog: Conv1d + BiGRU.  The GRU captures long-    │
# │              │ range dependencies across the node sequence (distant     │
# │              │ nodes in BFS order), mirroring BLSTM in DanQ.           │
# ├──────────────┼──────────────────────────────────────────────────────────┤
# │ HybridGraph  │ BiRen analog: one GNN message-passing round enriches    │
# │              │ node features before the Conv1d+BiGRU sees them.  The   │
# │              │ GNN round acts as a graph-aware k-mer embedding step.   │
# └──────────────┴──────────────────────────────────────────────────────────┘


class GraphBind(nn.Module):
    name = "GraphBind"

    def __init__(self, feat_dim: int = FEAT_DIM, n_filters: int = 32):
        super().__init__()
        self.conv = nn.Conv1d(feat_dim, n_filters, kernel_size=3, padding=1)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        H = F.relu(self.conv(X.permute(0, 2, 1)))  # [B, n_filters, L]
        H = H * mask.unsqueeze(1)
        H = H.max(dim=2).values  # global max pool → [B, n_filters]
        return self.fc(H).squeeze(-1)


class GraphSEA(nn.Module):
    name = "GraphSEA"

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(feat_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.fc1 = nn.Linear(128, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        H = F.relu(self.conv1(X.permute(0, 2, 1)))
        if H.shape[2] > 1:
            H = self.pool(H)
        H = F.relu(self.conv2(H))
        if H.shape[2] > 1:
            H = self.pool(H)
        H = F.relu(self.conv3(H))
        H = H.max(dim=2).values
        H = F.relu(self.fc1(H))
        H = F.dropout(H, p=0.3, training=self.training)
        return self.fc2(H).squeeze(-1)


class GraphQ(nn.Module):
    name = "GraphQ"

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.conv = nn.Conv1d(feat_dim, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.bigru = nn.GRU(32, hidden // 2, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(hidden, hidden // 2)
        self.fc2 = nn.Linear(hidden // 2, 1)

    def forward(self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        H = F.relu(self.conv(X.permute(0, 2, 1)))  # [B, 32, L]
        if H.shape[2] > 1:
            H = self.pool(H)
        H = H.permute(0, 2, 1)  # [B, L', 32]
        _, h_n = self.bigru(H)  # h_n: [2, B, hidden/2]
        h = torch.cat([h_n[0], h_n[1]], dim=1)  # [B, hidden]
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=0.3, training=self.training)
        return self.fc2(h).squeeze(-1)


class HybridGraph(nn.Module):
    """
    BiRen analog: GNN message-passing round (k-mer embedding analog) followed
    by Conv1d + BiGRU.

    The GNN round enriches each node's features with its immediate graph
    neighbourhood before the sequential model processes the node sequence.
    This is the graph equivalent of using word2vec/k-mer embeddings to
    pre-encode local sequence context in BiRen.
    """

    name = "HybridGraph"

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.W_msg = nn.Linear(feat_dim, 32, bias=False)  # GNN context weights
        self.W_self = nn.Linear(feat_dim, 32, bias=False)  # GNN self weights
        self.conv = nn.Conv1d(32, 32, kernel_size=3, padding=1)
        self.bigru = nn.GRU(32, hidden // 2, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(hidden, hidden // 2)
        self.fc2 = nn.Linear(hidden // 2, 1)

    def forward(self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # GNN round: H = ReLU( X W_self + D^{-1} A X W_msg )
        deg = A.sum(dim=-1).clamp(min=1.0)
        A_norm = A / deg.unsqueeze(-1)
        H = F.relu(self.W_self(X) + A_norm @ self.W_msg(X))  # [B, L, 32]
        H = H * mask.unsqueeze(-1)
        # Conv1d + BiGRU on enriched node sequence
        H_s = F.relu(self.conv(H.permute(0, 2, 1))).permute(0, 2, 1)  # [B, L, 32]
        _, h_n = self.bigru(H_s)
        h = torch.cat([h_n[0], h_n[1]], dim=1)
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=0.3, training=self.training)
        return self.fc2(h).squeeze(-1)


# =============================================================================
# Part 6: Training
# =============================================================================


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
) -> Tuple[nn.Module, float, float]:
    """Train model; return (model, val_acc, val_auc)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            logits = model(batch["X"], batch["A"], batch["mask"])
            loss = crit(logits, batch["y"])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(batch["y"])
            total += len(batch["y"])
        if epoch % 10 == 0 or epoch == epochs:
            print(f"    epoch={epoch:03d}  loss={total_loss / max(total, 1):.4f}")

    model.eval()
    y_true: list = []
    y_prob: list = []
    with torch.no_grad():
        for batch in val_loader:
            prob = torch.sigmoid(model(batch["X"], batch["A"], batch["mask"]))
            y_true.extend(batch["y"].tolist())
            y_prob.extend(prob.tolist())
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return model, acc, auc


# =============================================================================
# Part 7: Comparison Table  (deepRAM analog — Table 2 / Figure 5 in survey)
# =============================================================================


def comparison_table(results: list) -> str:
    """Print architecture comparison; return name of best model by AUC."""
    meta = {
        "GraphBind": ("1×Conv1d", "node-seq (one-hot analog)"),
        "GraphSEA": ("3×Conv1d", "node-seq (one-hot analog)"),
        "GraphQ": ("Conv1d+BiGRU", "node-seq (one-hot analog)"),
        "HybridGraph": ("GNN+Conv1d+BiGRU", "GNN-enriched node-seq"),
    }
    w = 60
    print("─" * w)
    print(f"  {'Model':<14} {'Layers':<17} {'Input type':<22} {'Acc':>6} {'AUC':>6}")
    print("─" * w)
    best_name, best_auc = "", -1.0
    for name, acc, auc, _ in sorted(
        results, key=lambda r: (0 if math.isnan(r[2]) else r[2]), reverse=True
    ):
        layers, inp = meta.get(name, ("?", "?"))
        acc_s = f"{acc:.4f}" if not math.isnan(acc) else "  n/a"
        auc_s = f"{auc:.4f}" if not math.isnan(auc) else "  n/a"
        mark = " ◄" if (not math.isnan(auc) and auc > best_auc) else ""
        print(f"  {name:<14} {layers:<17} {inp:<22} {acc_s:>6} {auc_s:>6}{mark}")
        if not math.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_name = name
    print("─" * w)
    print(f"  Best model: {best_name}  (AUC = {best_auc:.4f})")
    return best_name


# =============================================================================
# Part 8: Compression Report
# =============================================================================


def compress(
    model: nn.Module,
    G: nx.Graph,
    triangles: list,
    Elist: list,
    N: int,
    bpi: int,
    hops: int,
    threshold: float,
    batch_size: int = 32,
) -> None:
    """Score all triangles with the best model; greedily select for compression."""
    model.eval()

    # Score in batches for efficiency
    score_ds = MotifSeqDataset(G, [(t, 0) for t in triangles], hops=hops)
    score_loader = DataLoader(score_ds, batch_size=batch_size, shuffle=False)
    probs: list = []
    with torch.no_grad():
        for batch in score_loader:
            p = torch.sigmoid(model(batch["X"], batch["A"], batch["mask"]))
            probs.extend(p.tolist())

    scored = sorted(zip(probs, triangles), reverse=True)

    Eset = {(min(u, v), max(u, v)) for u, v in Elist}
    M_orig = len(Eset)
    N_orig = len({v for e in Eset for v in e})
    base = (N_orig + M_orig) * bpi

    selected: list = []
    covered: set = set()
    for prob, tri in scored:
        if prob < threshold:
            break
        edges = {
            (min(tri[0], tri[1]), max(tri[0], tri[1])),
            (min(tri[0], tri[2]), max(tri[0], tri[2])),
            (min(tri[1], tri[2]), max(tri[1], tri[2])),
        }
        if edges <= (Eset - covered):
            selected.append((tri, prob))
            covered |= edges

    E_rem = Eset - covered
    V_rem = {v for e in E_rem for v in e}
    compressed = len(selected) * 3 * bpi + (len(V_rem) + len(E_rem)) * bpi
    savings = base - compressed
    ratio = compressed / base if base > 0 else 1.0

    print(f"  Baseline bits   : {base}")
    print(f"  Compressed bits : {compressed}")
    print(f"  Savings         : {savings}  ({(1 - ratio) * 100:.1f}%)")
    print(f"  Triangles used  : {len(selected)}")
    print(f"  Edges covered   : {len(covered)} / {M_orig}")
    print(f"  Residual edges  : {len(E_rem)}")
    print("\n  Top 20 selected triangles:")
    for tri, p in selected[:20]:
        print(f"    {tri}   p={p:.4f}")
    if savings <= 0:
        print("\n  Note: no savings — try --epochs 50 or a lower --threshold.")


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Sequence-style DL graph compressor")
    parser.add_argument("--edges", type=str, default="data/test.edges")
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-pos", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sep = "=" * 70

    # ── Part 1 ──────────────────────────────────────────────────────────────
    print(sep)
    print("Part 1 — Load graph")
    print(sep)
    G = load_graph(args.edges)
    Elist = get_elist(G)
    N, M = G.number_of_nodes(), len(Elist)
    bpi = max(1, math.ceil(math.log2(max(G.nodes()) + 1)))
    print(f"  Nodes: {N}   Edges: {M}   bits_per_id: {bpi}")

    # ── Part 2 ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("Part 2 — Enumerate triangles")
    print(sep)
    triangles = enumerate_triangles(G)
    print(f"  Triangles found: {len(triangles)}")
    if not triangles:
        print("  No triangles — exiting.")
        return

    # ── Part 3 ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("Part 3 — Subgraph-to-sequence encoding")
    print(sep)
    print(f"  Sequence length  MAX_LEN  = {MAX_LEN}  (DNA window length analog)")
    print(f"  Node features    FEAT_DIM = {FEAT_DIM}  (nucleotide channels analog)")
    print(f"  Distance bins    MAX_DIST = {MAX_DIST}  (position-specific bins analog)")
    print(f"  BFS ordering: motif nodes first, then expanding neighbourhood")
    print(f"  h-hop radius: {args.hops}")

    # ── Part 4 ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("Part 4 — Build labelled samples")
    print(sep)
    samples = make_samples(G, triangles, Elist, N, bpi, max_pos=args.max_pos, seed=args.seed)
    n_pos = sum(1 for _, l in samples if l == 1)
    n_neg = sum(1 for _, l in samples if l == 0)
    print(f"  Total : {len(samples)}   Positive: {n_pos}   Negative: {n_neg}")
    print(f"  Augmentation: permutations of positive triangles (k-mer analog)")

    split = int(0.8 * len(samples))
    train_s = samples[:split]
    val_s = samples[split:]
    train_ds = MotifSeqDataset(G, train_s, hops=args.hops)
    val_ds = MotifSeqDataset(G, val_s, hops=args.hops)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    print(f"  Train: {len(train_s)}   Val: {len(val_s)}")

    # ── Parts 5 + 6 ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"Parts 5+6 — Build & train all four architectures ({args.epochs} epochs each)")
    print(sep)

    archs = [
        GraphBind(feat_dim=FEAT_DIM),
        GraphSEA(feat_dim=FEAT_DIM, hidden=args.hidden),
        GraphQ(feat_dim=FEAT_DIM, hidden=args.hidden),
        HybridGraph(feat_dim=FEAT_DIM, hidden=args.hidden),
    ]

    results: list = []
    trained: dict = {}
    for arch in archs:
        n_p = sum(p.numel() for p in arch.parameters())
        print(f"\n  [{arch.name}]  params={n_p}")
        m, acc, auc = train_one(arch, train_loader, val_loader, epochs=args.epochs, lr=args.lr)
        acc_s = f"{acc:.4f}" if not math.isnan(acc) else "n/a"
        auc_s = f"{auc:.4f}" if not math.isnan(auc) else "n/a"
        print(f"  → val_acc={acc_s}  val_auc={auc_s}")
        results.append((arch.name, acc, auc, n_p))
        trained[arch.name] = m

    # ── Part 7 ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("Part 7 — Architecture comparison  (deepRAM analog)")
    print(sep)
    best = comparison_table(results)

    # ── Part 8 ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"Part 8 — Compression report  (model: {best})")
    print(sep)
    compress(
        trained[best],
        G,
        triangles,
        Elist,
        N,
        bpi,
        hops=args.hops,
        threshold=args.threshold,
        batch_size=args.batch_size,
    )
    print(sep)


if __name__ == "__main__":
    main()
