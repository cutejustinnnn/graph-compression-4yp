"""
testmodelclassification.py
==========================
Graph Triangle Motif Classifier — DNA/RNA Survey Analogy
=========================================================

PAPER ANALOGY (Table 2 from Lanchantin et al. / Zeng et al. survey)
----------------------------------------------------------------------
DNA/RNA concept                 | Graph analogy used here
--------------------------------|--------------------------------------------
Sequence of nucleotides A/C/G/T | BFS-ordered node sequence from motif centre
Sequence window (k bases)       | Local subgraph neighbourhood (depth-2 BFS)
Motif / binding site            | Triangle (3-clique) in graph
One-hot encoding (4 channels)   | One-hot node features (17 channels)
k-mer / word2vec token          | Structural token: (deg_bucket, cc_bucket, role)
PSSM / PWM                      | Positional Structural Scoring Matrix (PSSM-G)
CNN filter (motif scanner)      | Conv1d over node-position axis
BiGRU (context model)           | BiGRU over BFS-ordered node sequence
Label 1 = binding site          | Label 1 = triangle saves bits (oracle)

SIX ARCHITECTURES (matching Table 2)
--------------------------------------
# Name          | Input    | Architecture
------------------------------------------------------------------
1 GraphBind     | one-hot  | Conv1d (single scale, ReLU + pool)
2 GraphSEA      | one-hot  | 3 × Conv1d (multi-scale, BN, pool)
3 GraphDilated  | one-hot  | Dilated Conv1d d=1,2,4 (wide receptive field)
4 GraphQ        | one-hot  | Conv1d → BiGRU (hybrid CNN+RNN = DanQ)
5 GraphKGRU     | k-gram   | Embedding → BiGRU (pure RNN, no CNN = KEGRU)
6 GraphRen      | k-gram   | Embedding → Conv1d → BiGRU (BiRen)

PIPELINE
---------
1. Read edges, build graph, enumerate triangles
2. Oracle labels (bit-cost comparison)
3. BFS subgraph encoding  → (X_oh, X_kg, mask)
4. Compute PSSM-G from positive samples
5. Print architecture table
6. Train all 6 models, print per-epoch loss/acc
7. Print comparison table (deepRAM analog)
8. Best model → greedy triangle compression report

Dependencies: torch, numpy, scikit-learn (for AUC), scipy (optional)
"""

# ============================================================
# Part 0 — Imports & Constants
# ============================================================
import math
import bisect
import sys
import collections
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    from sklearn.metrics import roc_auc_score

    _HAS_SKL = True
except ImportError:
    _HAS_SKL = False

# ---- Sequence / encoding constants ----
MAX_LEN = 32  # maximum BFS sequence length (= sequence window size)
MAX_DIST = 3  # BFS distance included in one-hot feature
FEAT_DIM = 2 + 3 + 3 * (MAX_DIST + 1)  # = 17   (see encode_subgraph)
# 2 = (degree_norm, clustering_coeff)
# 3 = (is_motif_node_0/1/2)
# 3*(MAX_DIST+1) = distance to each motif vertex, one-hot over 0..MAX_DIST

# ---- k-gram token constants ----
_DEG_CUT = [2, 5, 10]  # degree bucket boundaries → 4 buckets (0,1,2,3)
_CC_CUT = [0.33, 0.67]  # clustering bucket boundaries → 3 buckets
N_DEG = 4
N_CC = 3
N_ROLE = 4  # 0=motif-v0, 1=motif-v1, 2=motif-v2, 3=other
VOCAB = N_DEG * N_CC * N_ROLE + 1  # = 49  (token 0 reserved for padding)
EMB_DIM = 32

# ---- Training ----
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3
HIDDEN = 64
NEG_RATIO = 1  # negative samples per triangle

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Part 1 — Graph I/O and triangle enumeration
#            (unchanged from testmodel.py)
# ============================================================
def read_edges(path):
    edges = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if u != v:
                edges.append((u, v))
    return edges


def build_graph(edges):
    n = max(max(u, v) for u, v in edges)
    adj = [set() for _ in range(n + 1)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    for i in range(1, n + 1):
        adj[i] = sorted(adj[i])
    Elist = [(u, v) for u in range(1, n + 1) for v in adj[u] if v > u]
    return n, adj, Elist


def enumerate_triangles(n, adj):
    triangles = []
    for u in range(1, n + 1):
        Nu = [x for x in adj[u] if x > u]
        for i, v in enumerate(Nu):
            Nv_set = {x for x in adj[v] if x > v}
            for w in sorted(set(Nu[i + 1 :]) & Nv_set):
                triangles.append((u, v, w))
    return triangles


# ============================================================
# Part 2 — Oracle labels (bit-cost oracle)
#            Analogy: "Does this window contain a binding site?"
#            Here:    "Does encoding this triangle save bits?"
# ============================================================
def edge_key(a, b):
    return (a, b) if a < b else (b, a)


def bits_baseline(n, m, bpi):
    return (n + m) * bpi


def bits_after_triangle(n, Elist, tri, bpi):
    covered = {edge_key(tri[0], tri[1]), edge_key(tri[0], tri[2]), edge_key(tri[1], tri[2])}
    E_remain = [e for e in Elist if e not in covered]
    V_remain = {u for u, v in E_remain} | {v for u, v in E_remain}
    return 3 * bpi + (len(V_remain) + len(E_remain)) * bpi


def oracle_labels(n, adj, Elist, triangles):
    m = len(Elist)
    bpi = math.ceil(math.log2(n)) if n > 1 else 1
    b0 = bits_baseline(n, m, bpi)
    return [1 if bits_after_triangle(n, Elist, t, bpi) < b0 else 0 for t in triangles]


# ============================================================
# Part 3 — BFS-ordered subgraph encoding
#            Analogy: reading a DNA window in 5'→3' order
#
# ONE-HOT ENCODING (17 channels, FEAT_DIM):
#   ch 0   : degree / max_degree  (normalised continuous)
#   ch 1   : clustering coefficient
#   ch 2-4 : is_motif_vertex_0 / 1 / 2  (binary)
#   ch 5-8 : one-hot distance to motif vertex 0 (dist 0,1,2,3,≥4→capped)
#   ch 9-12: one-hot distance to motif vertex 1
#   ch13-16: one-hot distance to motif vertex 2
#
# K-GRAM ENCODING (integer token):
#   token_id = deg_bucket * N_CC * N_ROLE + cc_bucket * N_ROLE + role + 1
#   Analogous to a k-mer index used in KEGRU / BiRen
# ============================================================
def _clustering(node, adj):
    nbrs = set(adj[node])
    if len(nbrs) < 2:
        return 0.0
    count = sum(1 for a in nbrs for b in adj[a] if b in nbrs and b > a)
    possible = len(nbrs) * (len(nbrs) - 1) / 2
    return count / possible


def _token_id(degree, cc, role):
    """Structural k-gram token: (degree bucket, cc bucket, role) → int."""
    d = min(bisect.bisect_right(_DEG_CUT, degree), N_DEG - 1)
    c = min(bisect.bisect_right(_CC_CUT, cc), N_CC - 1)
    return d * N_CC * N_ROLE + c * N_ROLE + role + 1  # 0 reserved for padding


def encode_subgraph(adj, motif_vertices, max_deg):
    """
    BFS from motif_vertices[0] (then 1, 2 as tiebreak seeds).
    Returns:
        X_oh  : float32 [MAX_LEN, FEAT_DIM]  — one-hot analog
        X_kg  : int64   [MAX_LEN]             — k-gram token IDs
        mask  : bool    [MAX_LEN]             — True = real node
    """
    mv = list(motif_vertices)
    # BFS: motif vertices always occupy positions 0,1,2 (like "anchor" in sequence)
    visited = collections.OrderedDict()
    queue = collections.deque(mv)
    for v in mv:
        visited[v] = True
    while queue and len(visited) < MAX_LEN:
        node = queue.popleft()
        for nb in adj[node]:
            if nb not in visited and len(visited) < MAX_LEN:
                visited[nb] = True
                queue.append(nb)

    nodes = list(visited.keys())

    # precompute BFS distances from each motif vertex
    def bfs_dist(src):
        dist = {src: 0}
        q = collections.deque([src])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return dist

    dists = [bfs_dist(v) for v in mv]

    X_oh = np.zeros((MAX_LEN, FEAT_DIM), dtype=np.float32)
    X_kg = np.zeros(MAX_LEN, dtype=np.int64)
    mask = np.zeros(MAX_LEN, dtype=bool)

    for pos, node in enumerate(nodes):
        deg = len(adj[node])
        cc = _clustering(node, adj)
        role = mv.index(node) if node in mv else 3

        # one-hot features
        ch = 0
        X_oh[pos, ch] = deg / max(max_deg, 1)
        ch += 1
        X_oh[pos, ch] = cc
        ch += 1
        for r in range(3):
            X_oh[pos, ch] = 1.0 if role == r else 0.0
            ch += 1
        for mv_idx in range(3):
            d = min(dists[mv_idx].get(node, MAX_DIST + 1), MAX_DIST)
            X_oh[pos, ch + d] = 1.0
            ch += MAX_DIST + 1

        # k-gram token
        X_kg[pos] = _token_id(deg, cc, role)
        mask[pos] = True

    return X_oh, X_kg, mask


# ============================================================
# Part 4 — Build positive / negative dataset
# ============================================================
def build_dataset(edges_file):
    print(f"[1/4] Reading graph from {edges_file} ...")
    edges = read_edges(edges_file)
    n, adj, Elist = build_graph(edges)
    m = len(Elist)
    max_deg = max(len(adj[i]) for i in range(1, n + 1))
    print(f"      n={n}, m={m}")

    print("[2/4] Enumerating triangles ...")
    triangles = enumerate_triangles(n, adj)
    if not triangles:
        sys.exit("No triangles found — try a denser graph.")
    print(f"      {len(triangles)} triangles found")

    print("[3/4] Computing oracle labels ...")
    labels = oracle_labels(n, adj, Elist, triangles)
    pos_tri = [t for t, l in zip(triangles, labels) if l == 1]
    neg_tri = [t for t, l in zip(triangles, labels) if l == 0]
    print(f"      positive={len(pos_tri)}, negative={len(neg_tri)}")

    # balance: upsample or subsample negatives
    if not pos_tri:
        sys.exit("No positive triangles; oracle deems no triangle saves bits.")
    n_neg = min(len(neg_tri), len(pos_tri) * NEG_RATIO)
    neg_tri = random.sample(neg_tri, n_neg) if len(neg_tri) > n_neg else neg_tri
    all_tri = pos_tri + neg_tri
    all_labels = [1] * len(pos_tri) + [0] * len(neg_tri)

    print("[4/4] Encoding subgraphs ...")
    X_oh_list, X_kg_list, mask_list = [], [], []
    for tri in all_tri:
        xo, xk, mk = encode_subgraph(adj, tri, max_deg)
        X_oh_list.append(xo)
        X_kg_list.append(xk)
        mask_list.append(mk)

    X_oh = torch.tensor(np.array(X_oh_list), dtype=torch.float32)  # [N,MAX_LEN,17]
    X_kg = torch.tensor(np.array(X_kg_list), dtype=torch.long)  # [N,MAX_LEN]
    mask = torch.tensor(np.array(mask_list), dtype=torch.float32)  # [N,MAX_LEN]
    Y = torch.tensor(all_labels, dtype=torch.long)  # [N]

    return X_oh, X_kg, mask, Y, pos_tri, n, adj, Elist, max_deg


# ============================================================
# Part 5 — PSSM-G (Positional Structural Scoring Matrix for Graphs)
#            Analogy: Position Weight Matrix (PWM) in DNA motif detection
#
#  For each BFS position p in [0..MAX_LEN-1] and each one-hot channel c,
#  PSSM[p,c] = mean of X_oh[i,p,c] over all POSITIVE examples i.
#
#  Interpretation: if PSSM[p,c] is high, position p tends to have
#  feature c when the triangle IS a good compression target —
#  just as a high PWM column entry means a nucleotide is
#  conserved at that position in binding sites.
# ============================================================
def compute_pssm(X_oh, Y):
    """X_oh: [N, MAX_LEN, FEAT_DIM], Y: [N]."""
    pos_mask = Y == 1
    if pos_mask.sum() == 0:
        return torch.zeros(MAX_LEN, FEAT_DIM)
    pssm = X_oh[pos_mask].mean(dim=0)  # [MAX_LEN, FEAT_DIM]
    return pssm


def print_pssm_summary(pssm):
    print("\n[PSSM-G] Top-5 informative (position, channel, score):")
    flat = pssm.view(-1)
    topk = torch.topk(flat, 5)
    ch_names = (
        ["deg_norm", "cc"]
        + [f"is_mv{r}" for r in range(3)]
        + [f"d{i}_dist{d}" for i in range(3) for d in range(MAX_DIST + 1)]
    )
    for val, idx in zip(topk.values, topk.indices):
        pos = idx.item() // FEAT_DIM
        ch = idx.item() % FEAT_DIM
        name = ch_names[ch] if ch < len(ch_names) else f"ch{ch}"
        print(f"   pos={pos:2d}  channel={name:<12s}  mean={val:.4f}")


# ============================================================
# Part 6 — Six Model Architectures
#            All share the interface:
#              forward(self, X_oh, X_kg, mask) → logits [B, 2]
#            where X_oh [B, MAX_LEN, 17], X_kg [B, MAX_LEN], mask [B, MAX_LEN]
#
# ---- ARCHITECTURE TABLE (Table 2 analogy) ----
# Model         Input     CNN         RNN     Notes
# GraphBind     one-hot   1×Conv1d    -       DeepBind: single motif scanner
# GraphSEA      one-hot   3×Conv1d    -       DeepSEA:  stacked CNN + BN
# GraphDilated  one-hot   dilated     -       dilations 1→2→4, wide RF
# GraphQ        one-hot   1×Conv1d    BiGRU   DanQ: CNN features → RNN context
# GraphKGRU     k-gram    -           BiGRU   KEGRU: token emb + pure BiGRU
# GraphRen      k-gram    1×Conv1d    BiGRU   BiRen: token emb + CNN + BiGRU
# ============================================================


class GraphBind(nn.Module):
    """
    DeepBind analogy — one-hot input, single Conv1d layer.
    The CNN filter scans BFS-ordered node features like a sliding window
    scanning for binding-site patterns in a sequence.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(FEAT_DIM, HIDDEN, kernel_size=7, padding=3)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, X_oh, X_kg, mask):
        # X_oh: [B, L, C] → [B, C, L] for Conv1d
        x = X_oh.permute(0, 2, 1)
        x = F.relu(self.conv(x))  # [B, HIDDEN, L]
        x = self.pool(x).squeeze(-1)  # [B, HIDDEN]
        return self.head(x)


class GraphSEA(nn.Module):
    """
    DeepSEA analogy — three stacked Conv1d layers with BatchNorm.
    Captures hierarchical structural patterns:
      layer-1: local structural tokens (degree, clustering)
      layer-2: pairwise relations (which nodes are adjacent motif vertices)
      layer-3: global neighbourhood density patterns
    """

    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(FEAT_DIM, HIDDEN, 8, padding=4),
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(HIDDEN, HIDDEN, 8, padding=4),
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(HIDDEN, HIDDEN, 8, padding=4), nn.BatchNorm1d(HIDDEN), nn.ReLU()
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2)
        )

    def forward(self, X_oh, X_kg, mask):
        x = X_oh.permute(0, 2, 1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)


class GraphDilated(nn.Module):
    """
    Dilated CNN analogy — exponentially increasing dilation d=1,2,4.
    Captures multi-scale structural context without deep stacking:
      d=1: immediate neighbours in BFS (short-range)
      d=2: two hops in BFS order (medium-range)
      d=4: distant relatives in BFS (long-range)
    """

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(FEAT_DIM, HIDDEN, 5, dilation=1, padding=2)
        self.c2 = nn.Conv1d(HIDDEN, HIDDEN, 5, dilation=2, padding=4)
        self.c3 = nn.Conv1d(HIDDEN, HIDDEN, 5, dilation=4, padding=8)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, X_oh, X_kg, mask):
        x = X_oh.permute(0, 2, 1)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        x = self.pool(x).squeeze(-1)
        return self.head(x)


class GraphQ(nn.Module):
    """
    DanQ analogy — Conv1d extracts structural motif features,
    BiGRU models sequential (BFS-order) dependencies.
    The RNN captures how structural features evolve along the
    BFS traversal, analogous to DanQ's recurrent layer capturing
    inter-motif dependencies in genomic sequences.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(FEAT_DIM, HIDDEN, 7, padding=3)
        self.pool = nn.MaxPool1d(2)
        self.gru = nn.GRU(HIDDEN, HIDDEN // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2)
        )

    def forward(self, X_oh, X_kg, mask):
        x = X_oh.permute(0, 2, 1)  # [B, C, L]
        x = F.relu(self.conv(x))  # [B, H, L]
        x = self.pool(x)  # [B, H, L/2]
        x = x.permute(0, 2, 1)  # [B, L/2, H]
        out, _ = self.gru(x)
        x = out[:, -1, :]  # last hidden state
        return self.head(x)


class GraphKGRU(nn.Module):
    """
    KEGRU analogy — k-gram structural token embedding + BiGRU (NO CNN).
    Each node is treated as a 'k-mer': discretised (degree_bucket,
    clustering_bucket, role) → token_id → learnable embedding vector.
    The BiGRU then reads the embedded token sequence, just as KEGRU
    reads embedded k-mer sequences for TF binding prediction.
    """

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, EMB_DIM, padding_idx=0)
        self.gru = nn.GRU(
            EMB_DIM, HIDDEN // 2, batch_first=True, bidirectional=True, num_layers=2, dropout=0.2
        )
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, X_oh, X_kg, mask):
        x = self.emb(X_kg)  # [B, L, EMB_DIM]
        out, _ = self.gru(x)
        # masked mean pooling (ignore padding positions)
        m = mask.unsqueeze(-1)  # [B, L, 1]
        x = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(x)


class GraphRen(nn.Module):
    """
    BiRen analogy — k-gram embedding + Conv1d + BiGRU.
    Combines the token-level pattern detection of KEGRU with the
    local convolutional filter of DanQ:
      Embedding: token → dense structural vector
      Conv1d:    detect local BFS-order structural patterns
      BiGRU:     model long-range sequential dependencies
    """

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, EMB_DIM, padding_idx=0)
        self.conv = nn.Conv1d(EMB_DIM, HIDDEN, 7, padding=3)
        self.gru = nn.GRU(HIDDEN, HIDDEN // 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2)
        )

    def forward(self, X_oh, X_kg, mask):
        x = self.emb(X_kg).permute(0, 2, 1)  # [B, EMB, L]
        x = F.relu(self.conv(x)).permute(0, 2, 1)  # [B, L, H]
        out, _ = self.gru(x)
        m = mask.unsqueeze(-1)
        x = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(x)


# ============================================================
# Part 7 — Training & Evaluation
# ============================================================
def train_one_model(name, model, train_dl, val_dl):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    model.to(DEVICE)
    history = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for X_oh, X_kg, mask, y in train_dl:
            X_oh, X_kg, mask, y = (X_oh.to(DEVICE), X_kg.to(DEVICE), mask.to(DEVICE), y.to(DEVICE))
            opt.zero_grad()
            logits = model(X_oh, X_kg, mask)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * y.size(0)
        avg_loss = tot_loss / len(train_dl.dataset)

        # validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_probs = []
        val_true = []
        with torch.no_grad():
            for X_oh, X_kg, mask, y in val_dl:
                X_oh, X_kg, mask, y = (
                    X_oh.to(DEVICE),
                    X_kg.to(DEVICE),
                    mask.to(DEVICE),
                    y.to(DEVICE),
                )
                logits = model(X_oh, X_kg, mask)
                preds = logits.argmax(1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)
                val_probs += F.softmax(logits, 1)[:, 1].cpu().tolist()
                val_true += y.cpu().tolist()

        val_acc = val_correct / max(val_total, 1)
        auc = (
            roc_auc_score(val_true, val_probs)
            if _HAS_SKL and len(set(val_true)) > 1
            else float("nan")
        )
        history.append((avg_loss, val_acc, auc))

        if ep % 5 == 0:
            print(
                f"   [{name}] ep {ep:3d}/{EPOCHS}  "
                f"loss={avg_loss:.4f}  val_acc={val_acc:.3f}  auc={auc:.3f}"
            )

    # return final metrics
    best_acc = max(h[1] for h in history)
    best_auc = max((h[2] for h in history if not math.isnan(h[2])), default=float("nan"))
    return best_acc, best_auc, history


# ============================================================
# Part 8 — Compression report using best model
# ============================================================
def greedy_compression(model, n, adj, Elist, triangles, max_deg):
    """
    Greedily select triangles predicted as label=1 (saves bits),
    removing covered edges after each selection.
    Analogous to finding all predicted binding sites in a genome.
    """
    model.eval()
    model.to(DEVICE)
    bpi = math.ceil(math.log2(n)) if n > 1 else 1

    remaining_edges = set(tuple(e) for e in Elist)
    bits_saved = 0
    selected = 0

    for tri in triangles:
        e1, e2, e3 = (edge_key(tri[0], tri[1]), edge_key(tri[0], tri[2]), edge_key(tri[1], tri[2]))
        if not (e1 in remaining_edges and e2 in remaining_edges and e3 in remaining_edges):
            continue
        xo, xk, mk = encode_subgraph(adj, tri, max_deg)
        with torch.no_grad():
            xo_t = torch.tensor(xo, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            xk_t = torch.tensor(xk, dtype=torch.long).unsqueeze(0).to(DEVICE)
            mk_t = torch.tensor(mk, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            logit = model(xo_t, xk_t, mk_t)
            pred = logit.argmax(1).item()
        if pred == 1:
            # compute actual bit saving
            cur_m = len(remaining_edges)
            cur_V = {u for u, v in remaining_edges} | {v for u, v in remaining_edges}
            b_before = (len(cur_V) + cur_m) * bpi
            remaining_edges -= {e1, e2, e3}
            new_V = {u for u, v in remaining_edges} | {v for u, v in remaining_edges}
            b_after = 3 * bpi + (len(new_V) + len(remaining_edges)) * bpi
            bits_saved += b_before - b_after
            selected += 1

    m0 = len(Elist)
    V0 = {u for u, v in Elist} | {v for u, v in Elist}
    total_bits = (len(V0) + m0) * bpi
    print(f"\n[Compression] Triangles selected : {selected}")
    print(f"[Compression] Edges remaining    : {len(remaining_edges)}")
    print(f"[Compression] Bits before        : {total_bits}")
    print(f"[Compression] Estimated bits saved: {bits_saved}")
    ratio = 1 - (total_bits - bits_saved) / max(total_bits, 1)
    print(f"[Compression] Compression ratio  : {ratio:.4f}")


# ============================================================
# Part 9 — Main
# ============================================================
def print_arch_table():
    print("\n" + "=" * 72)
    print(" Architecture Table (DNA/RNA Survey → Graph Analogy)")
    print("=" * 72)
    rows = [
        ("GraphBind", "one-hot", "1×Conv1d", "-", "DeepBind"),
        ("GraphSEA", "one-hot", "3×Conv1d+BN", "-", "DeepSEA"),
        ("GraphDilated", "one-hot", "dilated d=1,2,4", "-", "Dilated CNN"),
        ("GraphQ", "one-hot", "1×Conv1d", "BiGRU", "DanQ"),
        ("GraphKGRU", "k-gram", "-", "BiGRU", "KEGRU"),
        ("GraphRen", "k-gram", "1×Conv1d", "BiGRU", "BiRen"),
    ]
    print(f"{'Model':<14} {'Input':<9} {'CNN':<18} {'RNN':<7} {'Paper Analog'}")
    print("-" * 72)
    for r in rows:
        print(f"{r[0]:<14} {r[1]:<9} {r[2]:<18} {r[3]:<7} {r[4]}")
    print("=" * 72 + "\n")


def print_comparison_table(results):
    print("\n" + "=" * 55)
    print(" Comparison Table (deepRAM analog)")
    print("=" * 55)
    print(f"{'Model':<14} {'Best Val Acc':>12} {'Best AUC':>10}")
    print("-" * 55)
    for name, acc, auc in sorted(results, key=lambda x: -x[1]):
        auc_s = f"{auc:.4f}" if not math.isnan(auc) else "  N/A"
        print(f"{name:<14} {acc:>12.4f} {auc_s:>10}")
    print("=" * 55)


if __name__ == "__main__":
    edges_file = sys.argv[1] if len(sys.argv) > 1 else "data/test.edges"
    print_arch_table()

    # --- load data ---
    X_oh, X_kg, mask, Y, pos_tri, n, adj, Elist, max_deg = build_dataset(edges_file)

    # --- PSSM-G ---
    pssm = compute_pssm(X_oh, Y)
    print_pssm_summary(pssm)

    # --- train/val split (80/20) ---
    N = len(Y)
    idx = torch.randperm(N)
    n_tr = int(0.8 * N)
    tr = idx[:n_tr]
    va = idx[n_tr:]

    def mk_dl(subset):
        ds = TensorDataset(X_oh[subset], X_kg[subset], mask[subset], Y[subset])
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    train_dl = mk_dl(tr)
    val_dl = mk_dl(va)

    # --- train all six architectures ---
    models = [
        ("GraphBind", GraphBind()),
        ("GraphSEA", GraphSEA()),
        ("GraphDilated", GraphDilated()),
        ("GraphQ", GraphQ()),
        ("GraphKGRU", GraphKGRU()),
        ("GraphRen", GraphRen()),
    ]

    results = []
    trained_models = {}
    for name, model in models:
        print(f"\n--- Training {name} ---")
        acc, auc, hist = train_one_model(name, model, train_dl, val_dl)
        results.append((name, acc, auc))
        trained_models[name] = model

    print_comparison_table(results)

    # --- best model compression ---
    best_name = max(results, key=lambda x: (x[1], 0 if math.isnan(x[2]) else x[2]))[0]
    print(f"\nBest model: {best_name}")
    greedy_compression(
        trained_models[best_name], n, adj, Elist, enumerate_triangles(n, adj), max_deg
    )
