"""
entropy_tree_triangle_selector.py

- Read edges file (space or comma separated).
- Enumerate triangles (u<v<w).
- Compute simple features per triangle.
- Compute oracle label by comparing bit cost if we encode this single triangle vs baseline adjacency-list.
- Train a CART decision tree to predict "good" triangles.
- Print rules (human readable).

Dependencies: numpy, scikit-learn
"""

import math
import sys
from collections import defaultdict
import numpy as np

try:
    from sklearn.tree import DecisionTreeClassifier, export_text
except Exception as e:
    DecisionTreeClassifier = None
    export_text = None
    print("scikit-learn not installed. Install with `pip install scikit-learn` to run training.")


# ---------- 1. Read edges robustly ----------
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
                u = int(parts[0])
                v = int(parts[1])
            except:
                continue
            if u == v:
                continue
            edges.append((u, v))
    return edges


# ---------- 2. Build adjacency and undirected edge list ----------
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


# ---------- 3. Enumerate triangles (u<v<w) ----------
def enumerate_triangles(n, adj):
    triangles = []
    for u in range(1, n + 1):
        Nu = [x for x in adj[u] if x > u]
        if not Nu:
            continue
        for i, v in enumerate(Nu):
            Nv = [x for x in adj[v] if x > v]
            cand = set(Nu[i + 1 :]).intersection(Nv)
            for w in sorted(cand):
                triangles.append((u, v, w))
    return triangles


# ---------- Helper: edge key and maps ----------
def edge_key(a, b):
    return (a, b) if a < b else (b, a)


def build_edge_map(Elist):
    return {edge_key(u, v): idx for idx, (u, v) in enumerate(Elist, start=1)}


# ---------- 4. Edge-triangle counts (for features) ----------
def compute_edge_triangle_counts(triangles, edge_map):
    m = len(edge_map)
    edge_tri_count = [0] * (m + 1)
    tri_edge_ids = []
    for u, v, w in triangles:
        e1 = edge_map[edge_key(u, v)]
        e2 = edge_map[edge_key(u, w)]
        e3 = edge_map[edge_key(v, w)]
        tri_edge_ids.append((e1, e2, e3))
        edge_tri_count[e1] += 1
        edge_tri_count[e2] += 1
        edge_tri_count[e3] += 1
    return edge_tri_count, tri_edge_ids


# ---------- 5. Features for a triangle ----------
def triangle_features(tri, adj, edge_tri_count):
    u, v, w = tri
    deg_u = len(adj[u])
    deg_v = len(adj[v])
    deg_w = len(adj[w])
    deg_mean = (deg_u + deg_v + deg_w) / 3.0
    deg_min = min(deg_u, deg_v, deg_w)
    deg_max = max(deg_u, deg_v, deg_w)

    # common neighbors counts for each edge
    cn_uv = len(set(adj[u]).intersection(adj[v]))
    cn_uw = len(set(adj[u]).intersection(adj[w]))
    cn_vw = len(set(adj[v]).intersection(adj[w]))
    cn_sum = cn_uv + cn_uw + cn_vw
    cn_mean = cn_sum / 3.0

    # edge-triangle counts sum (higher -> more overlap)
    # edge_map not available here, but we pass edge_tri_count precomputed by order of triangles mapping
    # We will compute edgeTriCountSum externally (caller provides)
    # Compute local induced density: for nodes {u,v,w} only (triangle), e=3, possible=3 -> p=1 (always)
    # But we can compute small neighborhood density: nodes = union of neighbors + u,v,w
    local_nodes = set(adj[u]) | set(adj[v]) | set(adj[w]) | {u, v, w}
    possible_edges = len(local_nodes) * (len(local_nodes) - 1) / 2
    # count existing edges within induced subgraph
    existing = 0
    for a in local_nodes:
        for b in adj[a]:
            if b in local_nodes and b > a:
                existing += 1
    p_local = existing / possible_edges if possible_edges > 0 else 0.0

    # Bernoulli edge entropy for induced subgraph (edge presence)
    p = p_local
    if p == 0 or p == 1:
        H_edge = 0.0
    else:
        H_edge = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

    # clustering coefficient approx for triangle nodes (avg)
    def clustering(node):
        nbrs = set(adj[node])
        if len(nbrs) < 2:
            return 0.0
        # count edges among neighbors
        count = 0
        for a in nbrs:
            for b in adj[a]:
                if b in nbrs and b > a:
                    count += 1
        possible = len(nbrs) * (len(nbrs) - 1) / 2
        return count / possible if possible > 0 else 0.0

    cc = (clustering(u) + clustering(v) + clustering(w)) / 3.0

    feats = {
        "deg_mean": deg_mean,
        "deg_min": deg_min,
        "deg_max": deg_max,
        "cn_sum": cn_sum,
        "cn_mean": cn_mean,
        "p_local": p_local,
        "H_edge": H_edge,
        "clust_mean": cc,
        "tri_internal_edges": 3,  # always 3 for triangle
    }
    return feats


# ---------- 6. Oracle label: compute bit cost if we encode this triangle alone ----------
def bits_baseline(n, m, bits_per_id):
    # baseline adjacency-list (single-record count style)
    return (n + m) * bits_per_id


def bits_after_triangle(n, Elist, triangle, bits_per_id):
    # Remove the three triangle edges from Elist (undirected u<v)
    covered = set(
        [
            edge_key(triangle[0], triangle[1]),
            edge_key(triangle[0], triangle[2]),
            edge_key(triangle[1], triangle[2]),
        ]
    )
    E_remain = [e for e in Elist if e not in covered]
    m_remain = len(E_remain)
    # encoding: triangle stored (3 IDs) + remaining adjacency-list (n + m_remain) * bits

    # === NEW: compute n_remaining correctly ===
    V_remain = set()
    for u, v in E_remain:
        V_remain.add(u)
        V_remain.add(v)
    n_remaining = len(V_remain)

    bits_tri = 3 * bits_per_id
    bits_remain = (n_remaining + m_remain) * bits_per_id
    # header = 2 * bits_per_id
    return bits_tri + bits_remain


# ---------- 7. Build dataset of features & labels ----------
def build_dataset(edges_file, max_examples=None):
    edges = read_edges(edges_file)
    n, adj, Elist = build_graph(edges)
    m = len(Elist)
    triangles = enumerate_triangles(n, adj)
    if len(triangles) == 0:
        raise SystemExit("No triangles.")
    edge_map = build_edge_map(Elist)
    edge_tri_count, tri_edge_ids = compute_edge_triangle_counts(triangles, edge_map)
    bits_per_id = math.ceil(math.log2(n)) if n > 1 else 1
    X = []
    y = []
    meta = []  # store triangle and some debug info
    for idx, tri in enumerate(triangles):
        feats = triangle_features(tri, adj, edge_tri_count)  # local features
        # compute tri edge tri-count sum (lookup from tri_edge_ids)
        eids = tri_edge_ids[idx]
        etc_sum = edge_tri_count[eids[0]] + edge_tri_count[eids[1]] + edge_tri_count[eids[2]]
        feats["edgeTriCountSum"] = etc_sum

        # Oracle label for selecting this triangle alone
        b_before = bits_baseline(n, m, bits_per_id)
        b_after = bits_after_triangle(n, Elist, tri, bits_per_id)
        label = 1 if (b_after < b_before) else 0

        # Compose feature vector in deterministic order
        fv = [
            feats["deg_mean"],
            feats["deg_min"],
            feats["deg_max"],
            feats["cn_sum"],
            feats["cn_mean"],
            feats["p_local"],
            feats["H_edge"],
            feats["clust_mean"],
            feats["edgeTriCountSum"],
        ]
        X.append(fv)
        y.append(label)
        meta.append((tri, b_before, b_after))
        if max_examples and idx + 1 >= max_examples:
            break
    return np.array(X), np.array(y), meta, (n, m, Elist)


# ---------- 8. Train decision tree (CART) and print rules ----------
def train_and_print_tree(X, y, feature_names, max_depth=4):
    if DecisionTreeClassifier is None:
        print("scikit-learn missing; cannot train tree.")
        return None
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=5)
    clf.fit(X, y)
    print("Training done. Tree rules:")
    rules = export_text(clf, feature_names=feature_names)
    print(rules)
    return clf


# ---------- 9. Main run ----------
if __name__ == "__main__":
    edges_file = "data/test.edges"
    print("Building dataset from:", edges_file)
    X, y, meta, (n, m, Elist) = build_dataset(
        edges_file, max_examples=None
    )  # None -> all triangles
    print("Examples:", X.shape[0], "Positive labels:", int(y.sum()))
    feature_names = [
        "deg_mean",
        "deg_min",
        "deg_max",
        "cn_sum",
        "cn_mean",
        "p_local",
        "H_edge",
        "clust_mean",
        "edgeTriCountSum",
    ]
    clf = train_and_print_tree(X, y, feature_names, max_depth=4)

    # Show a few labelled examples (triangle, b_before, b_after, label)
    print("\nSample labelled triangles (tri, b_before, b_after, label):")
    for i in range(min(10, len(meta))):
        tri, before, after = meta[i]
        print(tri, before, after, "label=", 1 if after < before else 0)
