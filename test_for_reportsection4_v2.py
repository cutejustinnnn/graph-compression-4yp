"""
SEAM v2 — Multi-Motif Comparison with Statistical Analysis
===========================================================
Extends the triangle-only SEAM analysis to five canonical graph motifs
following Besta et al., KDD 2022:

  M1 — Triangle     (k=3, 3 edges)
  M2 — Tailed-Tri   (k=4, 4 edges : triangle + one pendant vertex)
  M3 — 4-Cycle      (k=4, 4 edges : induced cycle C4, no chords)
  M4 — Diamond      (k=4, 5 edges : K4 minus one edge)
  M5 — 4-Clique     (k=4, 6 edges : complete graph K4)

For each (dataset, motif) pair the full SEAM pipeline is run:
  • Positive samples : all k!-valid ordered instances (motif edges satisfied)
  • Negative samples : k-tuples where NO permutation forms the motif
  • DGCNN classifier trained with permutation-augmented positive samples

Comparison (canonical-triangle / canonical-motif level):
  Original SEAM  = can_first_p  — probability from a single arbitrary ordering
  Modified SEAM  = can_mean_p   — mean probability over all valid orderings

Statistical analysis across datasets per motif type:
  • Paired t-test (scipy) : H0 = no AUC improvement from Modified SEAM
  • Mean ΔAUC ± std, Cohen's d, significance markers (*, **, ***)

Output figures (all saved to --save-dir):
  v2_motif_auc_summary.png  — grouped bar chart per motif, mean±std AUC
  v2_paper_table.png        — academic-style AUC table (datasets × motifs)
  v2_roc_<dataset>_<motif>.png — per-(dataset,motif) ROC curves

Usage
-----
  python test_for_reportsection4_v2.py
  python test_for_reportsection4_v2.py --motifs triangle tailed_tri four_clique
  python test_for_reportsection4_v2.py --edges fb-pages-food.edges --epochs 80
  python test_for_reportsection4_v2.py --max-inst 150 --epochs 60
"""

from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

try:
    from scipy import stats as _scipy_stats

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

# ── default datasets ───────────────────────────────────────────────────────────
DEFAULT_EDGES = [
    "data/aves-songbird-social.edges",
    "data/aves-weaver-social-11.edges",
    "data/copresence-InVS13.edges",
    # "data/aves-hens-pecking-order.edges",  # K32 complete graph → no negatives, skip
    # "data/fb-pages-food.edges",
    # "data/ia-dnc-corecipient.edges",
    # "data/soc-hamsterster.edges",
    # "data/fb-pages-politician.edges",
    # "data/soc-advogato.edges",
    # "data/soc-anybeat.edges",
    # "data/soc-themarker.edges",
]

# =============================================================================
# Section 1 — Motif specifications
# =============================================================================


@dataclass(frozen=True)
class MotifSpec:
    name: str
    k: int
    edges: Tuple[Tuple[int, int], ...]  # role-index pairs that must be edges


# M1 — Triangle (k=3)
MOTIF_TRIANGLE = MotifSpec(
    name="Triangle",
    k=3,
    edges=((0, 1), (0, 2), (1, 2)),
)

# M2 — Tailed-Tri (k=4): roles 0,1,2 form a triangle; role 3 is the pendant at role 2
MOTIF_TAILED = MotifSpec(
    name="Tailed-Tri",
    k=4,
    edges=((0, 1), (0, 2), (1, 2), (2, 3)),
)

# M3 — 4-Cycle (k=4): induced 4-cycle, no diagonals
MOTIF_4CYCLE = MotifSpec(
    name="4-Cycle",
    k=4,
    edges=((0, 1), (1, 2), (2, 3), (3, 0)),
)

# M4 — Diamond (k=4): K4 minus one edge; missing edge is (1,3)
#   degrees within motif: role0→3, role1→2, role2→3, role3→2
MOTIF_DIAMOND = MotifSpec(
    name="Diamond",
    k=4,
    edges=((0, 1), (0, 2), (0, 3), (1, 2), (2, 3)),
)

# M5 — 4-Clique (k=4): all 6 edges
MOTIF_4CLIQUE = MotifSpec(
    name="4-Clique",
    k=4,
    edges=((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
)

# M6 — Star-3 / K_{1,3} (k=4): hub at role 0, three leaves at roles 1,2,3
#   Induced star: leaves must be mutually non-adjacent (no edges among 1,2,3)
MOTIF_STAR3 = MotifSpec(
    name="Star-3",
    k=4,
    edges=((0, 1), (0, 2), (0, 3)),
)

ALL_MOTIFS: Dict[str, MotifSpec] = {
    "triangle": MOTIF_TRIANGLE,
    "tailed_tri": MOTIF_TAILED,
    "four_cycle": MOTIF_4CYCLE,
    "diamond": MOTIF_DIAMOND,
    "four_clique": MOTIF_4CLIQUE,
    "star3": MOTIF_STAR3,
}

# =============================================================================
# Section 2 — Graph I/O
# =============================================================================


def load_graph(path: str) -> nx.Graph:
    G = nx.Graph()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) >= 2:
            G.add_edge(parts[0], parts[1])
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


# =============================================================================
# Section 3 — Motif-instance enumeration
# =============================================================================


def _enum_triangles_raw(G: nx.Graph) -> List[tuple]:
    found: set = set()
    for u in G.nodes():
        nu = set(G.neighbors(u))
        for v in nu:
            for w in G.neighbors(v):
                if w != u and w in nu:
                    found.add(tuple(sorted((u, v, w), key=str)))
    return sorted(found, key=lambda t: tuple(map(str, t)))


def _check_motif(G: nx.Graph, verts: Sequence, motif: MotifSpec) -> bool:
    """True iff the ordered verts satisfy every motif edge."""
    return all(G.has_edge(verts[i], verts[j]) for i, j in motif.edges)


def _is_any_instance(G: nx.Graph, verts: Sequence, motif: MotifSpec) -> bool:
    """True iff at least one permutation of verts forms a motif instance."""
    for perm in permutations(verts):
        if _check_motif(G, perm, motif):
            return True
    return False


def enumerate_instances(
    G: nx.Graph, motif: MotifSpec, max_inst: int = 250, seed: int = 0
) -> List[tuple]:
    """
    Return up to max_inst canonical (sorted by str) k-tuples that contain a
    motif instance.  Each tuple represents one unique vertex set.
    """
    found: set = set()

    if motif is MOTIF_TRIANGLE:
        for tri in _enum_triangles_raw(G):
            found.add(tri)

    elif motif is MOTIF_TAILED:
        # triangle {a,b,c} + pendant d adjacent to exactly ONE triangle vertex
        for a, b, c in _enum_triangles_raw(G):
            for anchor, rest in [(a, (b, c)), (b, (a, c)), (c, (a, b))]:
                for d in G.neighbors(anchor):
                    if (
                        d not in (a, b, c)
                        and not G.has_edge(d, rest[0])
                        and not G.has_edge(d, rest[1])
                    ):
                        found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_4CYCLE:
        # induced C4: a-b-c-d-a, no chords (no a-c or b-d edge)
        for a in G.nodes():
            na = list(G.neighbors(a))
            for b in na:
                for c in G.neighbors(b):
                    if c == a:
                        continue
                    for d in G.neighbors(c):
                        if d in (a, b):
                            continue
                        if G.has_edge(d, a) and not G.has_edge(a, c) and not G.has_edge(b, d):
                            found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_DIAMOND:
        # Two triangles sharing one edge: vertex with degree 2 inside the
        # induced subgraph is the "pole"; the other two are "hubs"
        for a, b, c in _enum_triangles_raw(G):
            na = set(G.neighbors(a))
            nb = set(G.neighbors(b))
            nc = set(G.neighbors(c))
            # d adjacent to b,c but NOT a
            for d in (nb & nc) - {a, b, c}:
                if not G.has_edge(a, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))
            # d adjacent to a,c but NOT b
            for d in (na & nc) - {a, b, c}:
                if not G.has_edge(b, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))
            # d adjacent to a,b but NOT c
            for d in (na & nb) - {a, b, c}:
                if not G.has_edge(c, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_4CLIQUE:
        # All 6 edges among 4 vertices
        for a, b, c in _enum_triangles_raw(G):
            na = set(G.neighbors(a))
            nb = set(G.neighbors(b))
            nc = set(G.neighbors(c))
            for d in (na & nb & nc) - {a, b, c}:
                found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_STAR3:
        # Induced K_{1,3}: center connected to 3 leaves; no edges among leaves
        _rng = random.Random(seed)
        for center in G.nodes():
            nc = list(G.neighbors(center))
            if len(nc) < 3:
                continue
            if len(nc) > 60:
                nc = _rng.sample(nc, 60)
            for i in range(len(nc)):
                for j in range(i + 1, len(nc)):
                    if G.has_edge(nc[i], nc[j]):
                        continue
                    for k_ in range(j + 1, len(nc)):
                        if not G.has_edge(nc[i], nc[k_]) and not G.has_edge(nc[j], nc[k_]):
                            found.add(tuple(sorted([center, nc[i], nc[j], nc[k_]], key=str)))

    else:
        raise ValueError(f"enumerate_instances: unknown motif {motif.name}")

    inst = sorted(found, key=lambda t: tuple(map(str, t)))
    if len(inst) > max_inst:
        rng = random.Random(seed)
        rng.shuffle(inst)
        inst = inst[:max_inst]
    return inst


# =============================================================================
# Section 4 — Positive and negative sampling
# =============================================================================


@dataclass
class Sample:
    vertices: List
    label: int


def positive_samples_for_motif(
    G: nx.Graph, motif: MotifSpec, instances: List[tuple]
) -> List[Sample]:
    """
    For each canonical instance enumerate all k! orderings.
    Only orderings where every motif edge is satisfied are added.
    This means symmetric motifs (triangle, 4-clique) yield all k! samples;
    asymmetric ones (tailed-tri, diamond) yield fewer.
    """
    out: List[Sample] = []
    for inst in instances:
        for perm in permutations(inst):
            if _check_motif(G, perm, motif):
                out.append(Sample(vertices=list(perm), label=1))
    return out


def negative_samples_for_motif(
    G: nx.Graph, motif: MotifSpec, n_neg: int, seed: int
) -> List[Sample]:
    """
    Sample k-tuples where NO permutation forms a motif instance.
    Uses a mix of random k-tuples — for sparse graphs most random sets
    satisfy this condition quickly.
    """
    rng = random.Random(seed)
    nodes = list(G.nodes())
    if len(nodes) < motif.k:
        return []

    out: List[Sample] = []
    attempts = 0
    while len(out) < n_neg and attempts < n_neg * 300:
        attempts += 1
        verts = rng.sample(nodes, motif.k)
        rng.shuffle(verts)
        # Reject if ANY permutation of this vertex set satisfies the motif
        if not _is_any_instance(G, verts, motif):
            out.append(Sample(vertices=verts, label=0))
    return out[:n_neg]


# =============================================================================
# Section 5 — h-hop enclosing subgraph extraction  (SEAM §4.4)
# =============================================================================


def hop_subgraph(
    G: nx.Graph, motif_verts: Sequence, hops: int, max_size: Optional[int] = None
) -> List:
    inner = list(dict.fromkeys(motif_verts))
    visited = set(inner)
    frontier = set(inner)
    order = list(inner)
    for _ in range(hops):
        if max_size is not None and len(order) >= max_size:
            break
        nxt: set = set()
        for u in frontier:
            nxt.update(G.neighbors(u))
        nxt -= visited
        if max_size is not None:
            nxt = set(sorted(nxt, key=str)[: max_size - len(order)])
        visited |= nxt
        order.extend(sorted(nxt, key=str))
        frontier = nxt
        if not frontier:
            break
    return order


# =============================================================================
# Section 6 — SVD node embeddings  (approximating node2vec, SEAM §4.5)
# =============================================================================


def compute_svd_embeddings(G: nx.Graph, dim: int = 16) -> Dict:
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    idx = {v: i for i, v in enumerate(nodes)}
    actual_dim = min(dim, max(1, n - 2))
    try:
        import scipy.sparse as sp
        from scipy.sparse.linalg import svds

        rows, cols, data = [], [], []
        for u, v in G.edges():
            rows += [idx[u], idx[v]]
            cols += [idx[v], idx[u]]
            data += [1.0, 1.0]
        A_sp = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
        deg = np.array(A_sp.sum(axis=1)).flatten().clip(min=1.0)
        P_sp = sp.diags(1.0 / deg) @ A_sp
        U, _, _ = svds(P_sp, k=actual_dim)
        U = U.astype(np.float32)
    except Exception:
        A = np.zeros((n, n), dtype=np.float32)
        for u, v in G.edges():
            A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1.0
        P = A / A.sum(axis=1, keepdims=True).clip(min=1.0)
        U_full, _, _ = np.linalg.svd(P, full_matrices=False)
        U = U_full[:, :actual_dim].astype(np.float32)
    if actual_dim < dim:
        U = np.concatenate([U, np.zeros((n, dim - actual_dim), np.float32)], axis=1)
    return {v: U[idx[v]] for v in nodes}


# =============================================================================
# Section 7 — Feature matrix  (SEAM §4.6)
#   X_s = [X_si | X_E | X_H | X_L]  shape (s, 2 + emb_dim + 2k)
# =============================================================================


def build_features(
    G: nx.Graph,
    sub_nodes: List,
    motif_verts: Sequence,
    motif: MotifSpec,
    svd_emb: Dict,
    emb_dim: int,
    max_deg: Optional[int] = None,
    clust_dict: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    s = len(sub_nodes)
    local = {v: i for i, v in enumerate(sub_nodes)}
    sub = G.subgraph(sub_nodes)
    mv_set = set(motif_verts)
    k = motif.k

    A = np.zeros((s, s), dtype=np.float32)
    for u, v in sub.edges():
        A[local[u], local[v]] = A[local[v], local[u]] = 1.0

    if max_deg is None:
        max_deg = max((d for _, d in G.degree()), default=1)
    X_si = np.zeros((s, 2), dtype=np.float32)
    for v in sub_nodes:
        X_si[local[v], 0] = G.degree(v) / max_deg
        X_si[local[v], 1] = clust_dict[v] if clust_dict is not None else nx.clustering(G, v)

    X_E = np.zeros((s, emb_dim), dtype=np.float32)
    for v in sub_nodes:
        emb = svd_emb.get(v)
        if emb is not None:
            ln = min(len(emb), emb_dim)
            X_E[local[v], :ln] = emb[:ln]

    X_H = np.zeros((s, k), dtype=np.float32)
    for role, mv in enumerate(motif_verts):
        if mv in local:
            X_H[local[mv], role] = 1.0

    X_L = np.zeros((s, k), dtype=np.float32)
    for role, mv in enumerate(motif_verts):
        if mv not in sub:
            continue
        dist = nx.single_source_shortest_path_length(sub, mv)
        for v in sub_nodes:
            if v not in mv_set:
                X_L[local[v], role] = float(dist.get(v, s))

    return A, np.concatenate([X_si, X_E, X_H, X_L], axis=1)


# =============================================================================
# Section 8 — DGCNN classifier  (SEAM §4.8)
# =============================================================================


class GConvDGCNN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, A: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        Ahat = A + torch.eye(A.shape[-1], device=A.device).unsqueeze(0)
        deg = Ahat.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return torch.tanh(self.W(torch.bmm(Ahat / deg, H)))


class SortPooling(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, layer_outs: list, mask: torch.Tensor) -> torch.Tensor:
        Z = torch.cat(layer_outs, dim=-1)
        key = layer_outs[-1][:, :, -1] - (1.0 - mask) * 1e9
        _, perm = key.sort(dim=-1, descending=True)
        Z_sorted = torch.gather(Z, 1, perm.unsqueeze(-1).expand(-1, -1, Z.shape[-1]))
        B, N, C = Z_sorted.shape
        if N >= self.k:
            return Z_sorted[:, : self.k, :]
        return torch.cat([Z_sorted, torch.zeros(B, self.k - N, C, device=Z.device)], dim=1)


class DGCNNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, k: int = 30):
        super().__init__()
        self.k = k
        self.conv1 = GConvDGCNN(in_dim, hidden)
        self.conv2 = GConvDGCNN(hidden, hidden)
        self.conv3 = GConvDGCNN(hidden, 1)
        total_c = hidden + hidden + 1
        self.sort_pool = SortPooling(k)
        c1, c2 = 32, 32
        self.conv1d_1 = nn.Conv1d(1, c1, kernel_size=total_c, stride=total_c)
        self.pool1d = nn.MaxPool1d(kernel_size=2, stride=2)
        k5 = min(5, max(1, k // 2))
        self.conv1d_2 = nn.Conv1d(c1, c2, kernel_size=k5)
        flat_len = max(1, k // 2 - k5 + 1)
        self.fc1 = nn.Linear(c2 * flat_len, 128)
        self.drop = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, A, X, mask):
        h1 = self.conv1(A, X)
        h2 = self.conv2(A, h1)
        h3 = self.conv3(A, h2)
        Z = self.sort_pool([h1, h2, h3], mask)
        B, k, C = Z.shape
        z = Z.view(B, 1, k * C)
        z = F.relu(self.conv1d_1(z))
        z = self.pool1d(z)
        z = F.relu(self.conv1d_2(z))
        z = z.reshape(B, -1)
        return self.fc2(self.drop(F.relu(self.fc1(z))))


# =============================================================================
# Section 9 — Dataset and DataLoader
# =============================================================================


class MotifDataset(Dataset):
    def __init__(
        self,
        G,
        samples,
        motif,
        svd_emb,
        emb_dim,
        hops,
        max_sub_size=None,
        max_deg=None,
        clust_dict=None,
    ):
        self._cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        n = len(samples)
        for i, s in enumerate(samples):
            if i % 500 == 0:
                print(f"    [dataset] {i}/{n}...", flush=True)
            sub = hop_subgraph(G, s.vertices, hops, max_size=max_sub_size)
            A, X = build_features(
                G, sub, s.vertices, motif, svd_emb, emb_dim, max_deg=max_deg, clust_dict=clust_dict
            )
            self._cache.append(
                (torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32))
            )
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        A, X = self._cache[i]
        return {
            "A": A,
            "X": X,
            "y": torch.tensor(self.samples[i].label, dtype=torch.long),
            "sample": self.samples[i],
        }


def _collate(batch: list) -> dict:
    max_n = max(b["A"].shape[0] for b in batch)
    fd = batch[0]["X"].shape[1]
    As, Xs, masks, ys, samps = [], [], [], [], []
    for b in batch:
        n = b["A"].shape[0]
        pA = torch.zeros(max_n, max_n)
        pX = torch.zeros(max_n, fd)
        pm = torch.zeros(max_n)
        pA[:n, :n] = b["A"]
        pX[:n] = b["X"]
        pm[:n] = 1.0
        As.append(pA)
        Xs.append(pX)
        masks.append(pm)
        ys.append(b["y"])
        samps.append(b["sample"])
    return {
        "A": torch.stack(As),
        "X": torch.stack(Xs),
        "mask": torch.stack(masks),
        "y": torch.stack(ys),
        "samples": samps,
    }


# =============================================================================
# Section 10 — Training and evaluation
# =============================================================================


def train_model(model, train_dl, val_dl, epochs, lr, device):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = n_seen = 0
        for b in train_dl:
            A, X, mask, y = (
                b["A"].to(device),
                b["X"].to(device),
                b["mask"].to(device),
                b["y"].to(device),
            )
            opt.zero_grad()
            loss = crit(model(A, X, mask), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            n_seen += len(y)
        if ep % 20 == 0 or ep == epochs:
            acc, auc = _evaluate(model, val_dl, device)
            print(
                f"    epoch {ep:3d}/{epochs}  loss={total_loss/max(n_seen,1):.4f}  "
                f"val_acc={acc:.4f}  val_auc={auc:.4f}"
            )
    return model


@torch.no_grad()
def _evaluate(model, loader, device):
    model.eval()
    yt, yp = [], []
    for b in loader:
        logits = model(b["A"].to(device), b["X"].to(device), b["mask"].to(device))
        prob = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        yt.extend(b["y"].numpy().tolist())
        yp.extend(prob.tolist())
    pred = (np.array(yp) >= 0.5).astype(int)
    acc = float((pred == np.array(yt)).mean())
    auc = roc_auc_score(yt, yp) if len(set(yt)) > 1 else math.nan
    return acc, auc


@torch.no_grad()
def score_all(model, loader, device):
    model.eval()
    results = []
    for b in loader:
        logits = model(b["A"].to(device), b["X"].to(device), b["mask"].to(device))
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        for s, p in zip(b["samples"], probs):
            results.append((s.vertices, float(p), s.label))
    return results


# =============================================================================
# Section 11 — Canonical grouping and Modified SEAM scoring
# =============================================================================


def _build_canonical(all_scored):
    """
    Group all scored (vertices, p, label) by canonical sorted key.

    Original SEAM → can_first_p : probability from the first ordering encountered
    Modified SEAM → can_mean_p  : mean over ALL valid orderings for the same instance
    """
    can_p: Dict[tuple, list] = defaultdict(list)
    can_first: Dict[tuple, float] = {}
    can_lbl: Dict[tuple, int] = {}

    for verts, p, label in all_scored:
        ck = tuple(sorted(verts, key=str))
        can_p[ck].append(p)
        if ck not in can_first:
            can_first[ck] = p
        can_lbl[ck] = max(can_lbl.get(ck, 0), label)

    ck_list = sorted(can_p.keys(), key=lambda k: str(k))
    can_labels = np.array([can_lbl[ck] for ck in ck_list])
    can_first_p = np.array([can_first[ck] for ck in ck_list])
    can_mean_p = np.array([float(np.mean(can_p[ck])) for ck in ck_list])
    return ck_list, can_labels, can_first_p, can_mean_p


# =============================================================================
# Section 12 — Per-(dataset, motif) pipeline
# =============================================================================


def run_one_motif(G: nx.Graph, motif: MotifSpec, dataset_name: str, args) -> Optional[dict]:
    """
    Full SEAM pipeline for one (graph, motif) pair.
    Returns a result dict or None if the motif has no instances in G.
    """
    instances = enumerate_instances(G, motif, max_inst=args.max_inst, seed=args.seed)
    n_inst = len(instances)
    if n_inst == 0:
        print(f"    [{dataset_name}] {motif.name}: 0 instances — skipping")
        return None

    pos = positive_samples_for_motif(G, motif, instances)
    if len(pos) == 0:
        print(f"    [{dataset_name}] {motif.name}: no valid orderings — skipping")
        return None

    neg = negative_samples_for_motif(G, motif, n_neg=len(pos), seed=args.seed)
    if len(neg) == 0:
        print(
            f"    [{dataset_name}] {motif.name}: no valid negatives (graph too dense?) — skipping"
        )
        return None
    print(
        f"    [{dataset_name}] {motif.name}: {n_inst} instances  " f"pos={len(pos)}  neg={len(neg)}"
    )

    # Instance-level split: all k! orderings of a canonical instance go to the
    # same partition so val evaluation sees genuine test-time probabilities.
    inst_groups: dict = defaultdict(list)
    for s in pos:
        ck = tuple(sorted(s.vertices, key=str))
        inst_groups[ck].append(s)
    inst_keys = list(inst_groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(inst_keys)
    n_val_inst = max(1, int(len(inst_keys) * 0.10))
    train_pos = [s for ck in inst_keys[:-n_val_inst] for s in inst_groups[ck]]
    val_pos = [s for ck in inst_keys[-n_val_inst:] for s in inst_groups[ck]]
    rng.shuffle(neg)
    n_val_neg = max(1, int(len(neg) * 0.10))
    train_neg = neg[:-n_val_neg]
    val_neg = neg[-n_val_neg:]
    train_samps = train_pos + train_neg
    val_samps = val_pos + val_neg
    rng.shuffle(train_samps)
    rng.shuffle(val_samps)

    svd_emb = compute_svd_embeddings(G, dim=args.emb_dim)
    max_deg = max((d for _, d in G.degree()), default=1)
    clust_dict = nx.clustering(G)

    ds_kw = dict(
        G=G,
        motif=motif,
        svd_emb=svd_emb,
        emb_dim=args.emb_dim,
        hops=args.hops,
        max_sub_size=50,
        max_deg=max_deg,
        clust_dict=clust_dict,
    )
    train_ds = MotifDataset(samples=train_samps, **ds_kw)
    val_ds = MotifDataset(samples=val_samps, **ds_kw)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    in_dim = train_ds[0]["X"].shape[1]
    model = DGCNNClassifier(in_dim=in_dim, hidden=args.hidden, k=args.k_pool)
    print(
        f"    Model: DGCNN in_dim={in_dim}  params={sum(p.numel() for p in model.parameters()):,}"
    )
    model = train_model(model, train_dl, val_dl, args.epochs, args.lr, args.device)

    val_acc, val_auc = _evaluate(model, val_dl, args.device)
    print(f"    val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

    # Score val-only: train instances are memorised (p≈1.0) and would
    # collapse the gap between Original and Modified SEAM.
    score_val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate
    )
    all_scored = score_all(model, score_val_dl, args.device)

    ck_list, can_labels, can_first_p, can_mean_p = _build_canonical(all_scored)
    two_cls = len(set(can_labels.tolist())) > 1
    if not two_cls:
        print(f"    [{dataset_name}] {motif.name}: single class in canonical set — skip stats")
        return None

    orig_auc = roc_auc_score(can_labels, can_first_p)
    mod_auc = roc_auc_score(can_labels, can_mean_p)
    orig_acc = float(((can_first_p >= 0.5).astype(int) == can_labels).mean())
    mod_acc = float(((can_mean_p >= 0.5).astype(int) == can_labels).mean())

    # Threshold-sweep robustness: CV_B for Original vs Modified
    taus = [round(i / 10, 1) for i in range(1, 10)]
    bits_orig, bits_mod = [], []
    n, m = G.number_of_nodes(), G.number_of_edges()
    logn = math.ceil(math.log2(n)) if n > 1 else 1
    for tau in taus:
        for scores, blist in [(can_first_p, bits_orig), (can_mean_p, bits_mod)]:
            sel = [ck for ck, sc in zip(ck_list, scores) if sc >= tau]
            # greedy edge-disjoint packing (simplified: just count selected)
            used: set = set()
            T = 0
            for ck in sel:
                if motif.k == 3:
                    u, v, w = ck
                    eks = {
                        (min(u, v, key=str), max(u, v, key=str)),
                        (min(u, w, key=str), max(u, w, key=str)),
                        (min(v, w, key=str), max(v, w, key=str)),
                    }
                    if not eks & used:
                        used |= eks
                        T += 1
                else:
                    eks = set()
                    vl = list(ck)
                    for i2, j2 in motif.edges:
                        e = tuple(sorted([vl[i2], vl[j2]], key=str))
                        eks.add(e)
                    if not eks & used:
                        used |= eks
                        T += 1
            m_rem = max(m - len(used), 0)
            bits = 3 * T * logn + m_rem * logn
            blist.append(float(bits))

    cv_b_orig = float(np.std(bits_orig) / np.mean(bits_orig)) if np.mean(bits_orig) > 0 else 0.0
    cv_b_mod = float(np.std(bits_mod) / np.mean(bits_mod)) if np.mean(bits_mod) > 0 else 0.0

    return dict(
        dataset=dataset_name,
        motif=motif.name,
        motif_k=motif.k,
        n_inst=n_inst,
        n_pos=len(pos),
        n_neg=len(neg),
        val_acc=val_acc,
        val_auc=val_auc,
        orig_auc=orig_auc,
        mod_auc=mod_auc,
        orig_acc=orig_acc,
        mod_acc=mod_acc,
        delta_auc=mod_auc - orig_auc,
        delta_acc=mod_acc - orig_acc,
        cv_b_orig=cv_b_orig,
        cv_b_mod=cv_b_mod,
        can_labels=can_labels,
        can_first_p=can_first_p,
        can_mean_p=can_mean_p,
    )


# =============================================================================
# Section 13 — Statistical analysis
# =============================================================================


def compute_motif_stats(records: List[dict]) -> dict:
    """
    Paired t-test across datasets for one motif type.
    `records` = list of result dicts, one per (dataset, motif) pair.
    """
    orig = np.array([r["orig_auc"] for r in records])
    mod = np.array([r["mod_auc"] for r in records])
    diff = mod - orig

    out = dict(
        n=len(records),
        orig_mean=float(orig.mean()),
        orig_std=float(orig.std()),
        mod_mean=float(mod.mean()),
        mod_std=float(mod.std()),
        delta_mean=float(diff.mean()),
        delta_std=float(diff.std()),
    )

    if _HAS_SCIPY and len(records) >= 2:
        t, p = _scipy_stats.ttest_rel(mod, orig)
        out["t_stat"] = float(t)
        out["p_val"] = float(p)
        out["sig"] = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        out["cohen_d"] = float(diff.mean() / diff.std()) if diff.std() > 1e-9 else 0.0
    else:
        out.update(t_stat=math.nan, p_val=math.nan, sig="n/a", cohen_d=math.nan)
    return out


def print_stats_table(stats_by_motif: Dict[str, dict]) -> None:
    W = 95
    print("\n" + "=" * W)
    print("  Statistical Analysis: Modified SEAM vs Original SEAM (paired t-test across datasets)")
    print("=" * W)
    hdr = (
        f"  {'Motif':<14} {'n':>3}  "
        f"{'Orig AUC':>9}  {'Mod AUC':>9}  "
        f"{'ΔAUC (mean)':>12}  {'ΔAUC (std)':>11}  "
        f"{'t':>7}  {'p':>8}  {'sig':>4}  {'Cohen d':>8}"
    )
    print(hdr)
    print("  " + "─" * (W - 2))
    for motif_name, st in stats_by_motif.items():
        sig_s = st.get("sig", "n/a")
        t_s = (
            f"{st.get('t_stat', math.nan):+7.3f}"
            if not math.isnan(st.get("t_stat", math.nan))
            else "    n/a"
        )
        p_s = (
            f"{st.get('p_val', math.nan):.4f}"
            if not math.isnan(st.get("p_val", math.nan))
            else "   n/a"
        )
        cd_s = (
            f"{st.get('cohen_d', math.nan):+8.3f}"
            if not math.isnan(st.get("cohen_d", math.nan))
            else "     n/a"
        )
        print(
            f"  {motif_name:<14} {st['n']:>3}  "
            f"{st['orig_mean']:>9.4f}  {st['mod_mean']:>9.4f}  "
            f"{st['delta_mean']:>+12.4f}  {st['delta_std']:>11.4f}  "
            f"{t_s}  {p_s}  {sig_s:>4}  {cd_s}"
        )
    print("  " + "─" * (W - 2))
    print("  Significance: *** p<0.001  ** p<0.01  * p<0.05  ns not significant")
    print("=" * W)


# =============================================================================
# Section 14 — Plotting
# =============================================================================

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def plot_motif_auc_summary(
    records: List[dict],
    stats_by_motif: Dict[str, dict],
    motif_order: List[str],
    save_dir: str = ".",
) -> None:
    """
    Grouped bar chart: one pair of bars per motif type.
    Left bar  = Original SEAM mean AUC  (± std across datasets)
    Right bar = Modified SEAM mean AUC  (± std across datasets)
    Significance stars annotated above each motif group.
    """
    if not _HAS_MPL:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"
    C_SIG = "#27ae60"

    # Collect mean ± std per motif
    motif_labels, orig_means, orig_stds, mod_means, mod_stds, sigs = [], [], [], [], [], []
    for mname in motif_order:
        st = stats_by_motif.get(mname)
        if st is None:
            continue
        motif_labels.append(mname)
        orig_means.append(st["orig_mean"])
        orig_stds.append(st["orig_std"])
        mod_means.append(st["mod_mean"])
        mod_stds.append(st["mod_std"])
        sigs.append(st.get("sig", "n/a"))

    x = np.arange(len(motif_labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(9, len(motif_labels) * 2.4), 6), facecolor="white")

    b1 = ax.bar(
        x - w / 2,
        orig_means,
        w,
        yerr=orig_stds,
        capsize=5,
        color=C_ORIG,
        alpha=0.88,
        label="Original SEAM  (1 ordering)",
        edgecolor="white",
        error_kw=dict(elinewidth=1.2, ecolor="#333333"),
    )
    b2 = ax.bar(
        x + w / 2,
        mod_means,
        w,
        yerr=mod_stds,
        capsize=5,
        color=C_MOD,
        alpha=0.88,
        label="Modified SEAM  (avg k! orderings)",
        edgecolor="white",
        error_kw=dict(elinewidth=1.2, ecolor="#333333"),
    )
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=3, color=C_ORIG, fontweight="bold")
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=3, color=C_MOD, fontweight="bold")

    # Significance stars
    for i, sig in enumerate(sigs):
        if sig in ("*", "**", "***"):
            top = max(orig_means[i] + orig_stds[i], mod_means[i] + mod_stds[i]) + 0.07
            ax.text(
                x[i],
                top,
                sig,
                ha="center",
                va="bottom",
                fontsize=13,
                color=C_SIG,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(motif_labels, fontsize=11)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_ylim(0, 1.22)
    ax.set_title(
        "Multi-Motif Comparison: Original SEAM vs Modified SEAM\n"
        "Mean AUC-ROC ± std across datasets  "
        "(* p<0.05  ** p<0.01  *** p<0.001  by paired t-test)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3, ls="--")
    ax.set_axisbelow(True)

    plt.tight_layout()
    fname = f"{save_dir}/v2_motif_auc_summary.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


def plot_paper_table(
    records: List[dict],
    motif_order: List[str],
    stats_by_motif: Dict[str, dict],
    save_dir: str = ".",
) -> None:
    """
    Academic-style table figure: rows = datasets, columns = (Orig, Mod, Δ) per motif.
    Cells with Modified > Original are highlighted green.
    Bottom rows show mean ± std and significance.
    """
    if not _HAS_MPL:
        return

    # Only motifs that have at least one result
    active_motifs = [m for m in motif_order if any(r["motif"] == m for r in records)]
    datasets = sorted({r["dataset"] for r in records})

    # Build lookup: (dataset, motif) → record
    lookup: Dict[tuple, dict] = {(r["dataset"], r["motif"]): r for r in records}

    # Column groups: each motif → 3 columns: Orig, Mod, Δ
    ncols = len(active_motifs) * 3 + 1  # +1 for Dataset column
    nrows = len(datasets) + 3  # +3: header(×2) + mean row

    col_labels_top = [""]
    for m in active_motifs:
        col_labels_top += [m, "", ""]

    col_labels_bot = ["Dataset"]
    for _ in active_motifs:
        col_labels_bot += ["Orig", "Mod", "Δ"]

    C_HIGHLIGHT = "#D6EFD8"
    C_WHITE = "white"
    C_HEADER = "#EAF2FB"

    cell_text = []
    cell_colors = []

    for ds in datasets:
        row_text = [ds]
        row_c = [C_WHITE]
        for m in active_motifs:
            rec = lookup.get((ds, m))
            if rec is None:
                row_text += ["—", "—", "—"]
                row_c += [C_WHITE] * 3
            else:
                orig = rec["orig_auc"]
                mod = rec["mod_auc"]
                delta = mod - orig
                row_text += [f"{orig:.3f}", f"{mod:.3f}", f"{delta:+.3f}"]
                highlight = C_HIGHLIGHT if delta >= 0 else "#FADBD8"
                row_c += [C_WHITE, highlight, highlight]
        cell_text.append(row_text)
        cell_colors.append(row_c)

    # Mean ± std row
    row_text = ["Mean ± std"]
    row_c = [C_WHITE]
    for m in active_motifs:
        st = stats_by_motif.get(m)
        if st is None:
            row_text += ["—", "—", "—"]
            row_c += [C_WHITE] * 3
        else:
            sig = st.get("sig", "")
            delta_s = f"{st['delta_mean']:+.3f}{sig}"
            row_text += [
                f"{st['orig_mean']:.3f}±{st['orig_std']:.3f}",
                f"{st['mod_mean']:.3f}±{st['mod_std']:.3f}",
                delta_s,
            ]
            row_c += [C_WHITE] * 3
    cell_text.append(row_text)
    cell_colors.append(row_c)

    # Figure
    row_h = 0.38
    fig_h = 2.4 + (len(datasets) + 2) * row_h + 0.8
    fig_w = 2.5 + len(active_motifs) * 5.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.axis("off")

    # Two header rows merged manually via text
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels_bot,
        cellColours=cell_colors,
        colColours=[C_HEADER] * ncols,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.9)
    tbl.auto_set_column_width(list(range(ncols)))

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#aaaaaa")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(C_HEADER)
            cell.set_text_props(fontweight="bold", fontsize=8.5)
        if row == len(datasets) + 1:  # mean row
            cell.set_text_props(fontweight="bold", fontsize=8)

    fig.text(
        0.5,
        0.99,
        "Table: AUC-ROC Comparison — Original SEAM vs Modified SEAM\n"
        "across Motif Types and Datasets",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Orig = Original SEAM (single ordering)  |  "
        "Mod = Modified SEAM (mean over all valid orderings)  |  "
        "Δ = Mod − Orig\n"
        "Green cells: Modified SEAM improves.  "
        "Significance: * p<0.05  ** p<0.01  *** p<0.001  (paired t-test across datasets)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        style="italic",
        color="#444444",
    )

    plt.savefig(f"{save_dir}/v2_paper_table.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {save_dir}/v2_paper_table.png")


def plot_roc_per_motif(record: dict, save_dir: str = ".") -> None:
    """ROC curves for one (dataset, motif) pair."""
    if not _HAS_MPL:
        return
    can_labels = record["can_labels"]
    can_first_p = record["can_first_p"]
    can_mean_p = record["can_mean_p"]
    if len(set(can_labels.tolist())) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"

    fpr_s, tpr_s, _ = roc_curve(can_labels, can_first_p)
    fpr_p, tpr_p, _ = roc_curve(can_labels, can_mean_p)
    auc_s = roc_auc_score(can_labels, can_first_p)
    auc_p = roc_auc_score(can_labels, can_mean_p)

    fig, ax = plt.subplots(figsize=(5.5, 5), facecolor="white")
    ax.plot(fpr_s, tpr_s, color=C_ORIG, lw=2.0, label=f"Original SEAM  (AUC={auc_s:.3f})")
    ax.plot(fpr_p, tpr_p, color=C_MOD, lw=2.0, ls="--", label=f"Modified SEAM  (AUC={auc_p:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.fill_between(fpr_p, tpr_p, alpha=0.07, color=C_MOD)

    delta = auc_p - auc_s
    sign = "+" if delta >= 0 else ""
    ax.text(
        0.5,
        0.05,
        f"ΔAUC = {sign}{delta:.4f}",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#c0392b" if delta >= 0 else "#2980b9",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f8f8", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.set_title(f'ROC — {record["motif"]}  [{record["dataset"]}]', fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.3, ls="--")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.08)

    plt.tight_layout()
    tag = record["motif"].lower().replace("-", "_").replace(" ", "_")
    fname = f"{save_dir}/v2_roc_{record['dataset']}_{tag}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {fname}")


def plot_paper_motif_table(
    records: List[dict], motif_order: List[str], save_dir: str = "."
) -> None:
    """
    Paper-style comparison table (SEAM Fig. 5–7 style).

    Layout
    ------
    • One row-group per dataset (shaded section-header band).
    • Two rows per dataset: ○ Original SEAM / ● Modified SEAM.
    • Columns: each active motif type (AUC-ROC × 100 → %).
    • Cell background: RdYlGn gradient normalised per column.
    • Bold cell value = higher in the (Original, Modified) pair.

    Saved as v2_paper_comparison.png
    """
    if not _HAS_MPL:
        return

    active = [m for m in motif_order if any(r["motif"] == m for r in records)]
    datasets = sorted({r["dataset"] for r in records})
    lookup = {(r["dataset"], r["motif"]): r for r in records}

    if not active or not datasets:
        return

    # ── collect values ─────────────────────────────────────────────────────
    # table_data: (ds_name, orig_vals[], mod_vals[])
    table_data = []
    for ds in datasets:
        orig_v, mod_v = [], []
        for m in active:
            rec = lookup.get((ds, m))
            orig_v.append(rec["orig_auc"] * 100 if rec else math.nan)
            mod_v.append(rec["mod_auc"] * 100 if rec else math.nan)
        table_data.append((ds, orig_v, mod_v))

    n_cols = len(active)

    # ── per-column colour normalisation ────────────────────────────────────
    col_min, col_max = [], []
    for j in range(n_cols):
        vals = [v for _, ov, mv in table_data for v in (ov[j], mv[j]) if not math.isnan(v)]
        col_min.append(min(vals) if vals else 0.0)
        col_max.append(max(vals) if vals else 100.0)

    cmap = plt.cm.RdYlGn

    def _bg(val, j):
        if math.isnan(val):
            return "#E8E8E8"
        rng = col_max[j] - col_min[j]
        norm = (val - col_min[j]) / (rng if rng > 1e-6 else 1.0)
        return cmap(np.clip(norm * 0.82 + 0.09, 0.0, 1.0))

    def _tc(bg):
        if isinstance(bg, str):
            return "#444444"
        r, g, b, _ = bg
        return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.45 else "#111111"

    # ── layout constants (inches) ──────────────────────────────────────────
    LW = 2.30
    CW = max(1.20, 9.0 / max(n_cols, 1))
    RH = 0.44
    SH = 0.30
    HH = 0.52
    PAD = 0.15

    n_ds = len(table_data)
    fig_w = PAD + LW + n_cols * CW + PAD
    fig_h = PAD + 0.70 + HH + n_ds * (SH + 2 * RH) + 0.38 + PAD

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    def _rect(x, y, w, h, fc, ec="none", lw=0.0):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw))

    x0 = PAD
    y = fig_h - PAD

    # ── title ──────────────────────────────────────────────────────────────
    y -= 0.55
    ax.text(
        fig_w / 2,
        y + 0.40,
        "AUC-ROC Comparison across Motif Types: Original vs Modified SEAM",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        fig_w / 2,
        y + 0.13,
        "Original SEAM: single ordering score  |  "
        "Modified SEAM: mean over all valid orderings per motif instance",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    # ── column headers ─────────────────────────────────────────────────────
    y -= HH
    _rect(x0, y, LW, HH, "#1A3A5C")
    ax.text(
        x0 + LW / 2,
        y + HH / 2,
        "Dataset / Method",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="white",
    )
    for j, m in enumerate(active):
        cx = x0 + LW + j * CW
        _rect(cx, y, CW, HH, "#1A3A5C")
        if j:
            ax.plot([cx, cx], [y, y + HH], color="white", lw=0.5)
        ax.text(
            cx + CW / 2,
            y + HH / 2,
            m,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white",
        )

    # ── data rows ──────────────────────────────────────────────────────────
    for ds_name, orig_vals, mod_vals in table_data:
        y -= SH
        total_w = LW + n_cols * CW
        _rect(x0, y, total_w, SH, "#D5E8F3")
        ax.text(
            x0 + 0.12,
            y + SH / 2,
            ds_name,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1A3A5C",
        )

        for method_idx, (label, vals, other) in enumerate(
            [
                ("○  Original SEAM", orig_vals, mod_vals),
                ("●  Modified SEAM", mod_vals, orig_vals),
            ]
        ):
            is_mod = method_idx == 1
            y -= RH
            _rect(x0, y, LW, RH, "#EBF5FB" if is_mod else "#FDFDFD")
            lc = "#C0392B" if is_mod else "#2166AC"
            ax.text(
                x0 + 0.14,
                y + RH / 2,
                label,
                ha="left",
                va="center",
                fontsize=8.5,
                color=lc,
                fontweight="bold" if is_mod else "normal",
            )

            for j, (val, oth) in enumerate(zip(vals, other)):
                cx = x0 + LW + j * CW
                bg = _bg(val, j)
                tc = _tc(bg)
                bold = not math.isnan(val) and (math.isnan(oth) or val >= oth)
                _rect(cx, y, CW, RH, bg, ec="white", lw=0.6)
                txt = "—" if math.isnan(val) else f"{val:.2f}"
                ax.text(
                    cx + CW / 2,
                    y + RH / 2,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=tc,
                    fontweight="bold" if bold else "normal",
                )

        ax.plot([x0, x0 + total_w], [y, y], color="#AAAAAA", lw=0.8)

    # ── caption ────────────────────────────────────────────────────────────
    ax.text(
        fig_w / 2,
        PAD + 0.22,
        "Values: AUC-ROC × 100.  Bold = higher in (Original, Modified) pair.  "
        "Cell colour: red (low) → yellow → green (high), normalised per motif column.",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#555555",
        style="italic",
    )

    fname = f"{save_dir}/v2_paper_comparison.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


def plot_cvb_heatmap(records: List[dict], motif_order: List[str], save_dir: str = ".") -> None:
    """
    Heatmap: rows = datasets, columns = motif types.
    Cell value = CV_B(Mod) - CV_B(Orig)  (negative = Modified more robust).
    """
    if not _HAS_MPL:
        return

    active = [m for m in motif_order if any(r["motif"] == m for r in records)]
    datasets = sorted({r["dataset"] for r in records})
    lookup = {(r["dataset"], r["motif"]): r for r in records}

    data = np.full((len(datasets), len(active)), np.nan)
    for i, ds in enumerate(datasets):
        for j, m in enumerate(active):
            rec = lookup.get((ds, m))
            if rec:
                data[i, j] = rec["cv_b_mod"] - rec["cv_b_orig"]

    fig, ax = plt.subplots(
        figsize=(max(6, len(active) * 1.8), max(4, len(datasets) * 0.55 + 1.5)), facecolor="white"
    )
    vmax = np.nanmax(np.abs(data)) if not np.all(np.isnan(data)) else 0.1
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(active)))
    ax.set_xticklabels(active, fontsize=10)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=8.5)

    for i in range(len(datasets)):
        for j in range(len(active)):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="black" if abs(v) < vmax * 0.6 else "white",
                )

    plt.colorbar(
        im, ax=ax, label="ΔCV_B  (Mod − Orig)  ↓ negative = Modified more robust", shrink=0.8
    )
    ax.set_title(
        "Threshold Robustness Gain: Modified SEAM vs Original SEAM\n"
        "ΔCV_B per (dataset, motif)  — green = Modified is more robust",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/v2_cvb_heatmap.png"
    plt.savefig(fname, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


# =============================================================================
# Section 15 — Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SEAM v2 — Multi-Motif Comparison with Statistical Analysis"
    )
    parser.add_argument("--edges", nargs="+", default=DEFAULT_EDGES)
    parser.add_argument(
        "--motifs",
        nargs="+",
        default=list(ALL_MOTIFS.keys()),
        choices=list(ALL_MOTIFS.keys()),
        help="Motif types to evaluate (default: all five)",
    )
    parser.add_argument(
        "--max-inst",
        type=int,
        default=200,
        help="Max motif instances per (dataset, motif) pair (default 200)",
    )
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--k-pool", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-dir", default=".")
    args = parser.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    selected_motifs = [ALL_MOTIFS[m] for m in args.motifs]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    all_records: List[dict] = []

    print("\n" + "═" * 80)
    print("  SEAM v2 — Multi-Motif Comparison")
    print(f"  Motifs  : {[m.name for m in selected_motifs]}")
    print(f"  Datasets: {args.edges}")
    print("═" * 80)

    for ep in args.edges:
        if not Path(ep).exists():
            print(f"  [SKIP] {ep} — file not found")
            continue
        G = load_graph(ep)
        name = Path(ep).stem
        n, m = G.number_of_nodes(), G.number_of_edges()
        print(f"\n── Dataset: {name}  (n={n:,}, m={m:,}) ──")

        for motif in selected_motifs:
            rec = run_one_motif(G, motif, name, args)
            if rec is not None:
                all_records.append(rec)
                plot_roc_per_motif(rec, args.save_dir)

    if not all_records:
        print("\nNo results collected — check dataset files and motif types.")
        return

    # ── Console summary table ────────────────────────────────────────────────
    W = 90
    print("\n" + "=" * W)
    print("  Per-(Dataset, Motif) AUC Summary")
    print("=" * W)
    print(
        f"  {'Dataset':<28}  {'Motif':<14}  {'Orig AUC':>9}  {'Mod AUC':>9}  "
        f"{'ΔAUC':>8}  {'CV_B↓':>7}"
    )
    print("  " + "─" * (W - 2))
    for r in sorted(all_records, key=lambda x: (x["dataset"], x["motif"])):
        sig_cvb = "✓" if r["cv_b_mod"] <= r["cv_b_orig"] else " "
        print(
            f"  {r['dataset']:<28}  {r['motif']:<14}  "
            f"{r['orig_auc']:>9.4f}  {r['mod_auc']:>9.4f}  "
            f"{r['delta_auc']:>+8.4f}  {sig_cvb:>7}"
        )
    print("=" * W)

    # ── Statistical analysis per motif ───────────────────────────────────────
    stats_by_motif: Dict[str, dict] = {}
    motif_order = [m.name for m in selected_motifs]
    for motif in selected_motifs:
        recs = [r for r in all_records if r["motif"] == motif.name]
        if len(recs) >= 2:
            stats_by_motif[motif.name] = compute_motif_stats(recs)

    if stats_by_motif:
        print_stats_table(stats_by_motif)

    # ── Cross-motif plots ────────────────────────────────────────────────────
    if stats_by_motif:
        plot_motif_auc_summary(all_records, stats_by_motif, motif_order, args.save_dir)
    if len(all_records) >= 2:
        plot_paper_table(all_records, motif_order, stats_by_motif, args.save_dir)
        plot_paper_motif_table(all_records, motif_order, args.save_dir)
        plot_cvb_heatmap(all_records, motif_order, args.save_dir)

    # ── Final counts ─────────────────────────────────────────────────────────
    print(f"\nDone.  {len(all_records)} (dataset, motif) pairs evaluated.")
    print(f"PNGs written to: {args.save_dir}/")
    if stats_by_motif:
        wins = sum(1 for r in all_records if r["delta_auc"] >= 0)
        print(
            f"Modified SEAM ≥ Original SEAM on {wins}/{len(all_records)} pairs "
            f"({100*wins/len(all_records):.0f}%)."
        )


if __name__ == "__main__":
    main()
