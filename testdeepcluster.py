#!/usr/bin/env python3
"""
gae_cluster_and_bits.py

Lightweight pipeline that:
 - reads an edge list (tries /mnt/data/test.edges; falls back to a demo SBM)
 - computes a low-rank embedding using SVD (linear GAE proxy)
 - runs k-means for several cluster counts
 - computes hybrid bits metric (triplet packing + adjacency for internal clusters + inter-cluster edges)
 - plots bits vs number of clusters and visualizes best clustering

Dependencies: networkx, numpy, scikit-learn, matplotlib
"""

import os
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
from collections import defaultdict

# ---------- CONFIG ----------
edges_path = "data/soc-hamsterster.edges"
latent_dims = [2, 4, 8, 16]  # SVD dims to try (proxy for embedding capacity)
cluster_nums = [2, 4, 8, 16]  # k values to try (clusters)
n_init_kmeans = 10
random_seed = 42
# ----------------------------

np.random.seed(random_seed)


def load_edge_list(path):
    if not os.path.exists(path):
        return None
    return nx.read_edgelist(path, nodetype=int)


def make_demo_graph():
    # small SBM-like graph with triangles so triplet encoding has something to work on
    sizes = [80, 60, 40]
    p_in = 0.08
    p_out = 0.005
    G = nx.Graph()
    n = sum(sizes)
    G.add_nodes_from(range(n))
    block_starts = np.cumsum([0] + sizes[:-1])
    blocks = [list(range(block_starts[i], block_starts[i] + sizes[i])) for i in range(len(sizes))]
    import itertools

    for b in blocks:
        for u in b:
            for v in b:
                if u < v and np.random.rand() < p_in:
                    G.add_edge(u, v)
    for a, b in itertools.combinations(blocks, 2):
        for u in a:
            for v in b:
                if np.random.rand() < p_out:
                    G.add_edge(u, v)
    # add random triangles inside blocks
    for _ in range(100):
        b = blocks[np.random.randint(len(blocks))]
        if len(b) >= 3:
            tri = np.random.choice(b, 3, replace=False)
            G.add_edge(tri[0], tri[1])
            G.add_edge(tri[0], tri[2])
            G.add_edge(tri[1], tri[2])
    return G


# triangle enumeration (global) used for greedy triangle packing
def enumerate_triangles(G):
    adj = {v: set(G[v]) for v in G.nodes()}
    triangles = []
    edge_tri = defaultdict(int)
    for u in sorted(G.nodes()):
        Nu = [v for v in adj[u] if v > u]
        for i, v in enumerate(Nu):
            Nv = [x for x in adj[v] if x > v]
            common = set(Nu[i + 1 :]).intersection(Nv)
            for w in sorted(common):
                triangles.append((u, v, w))
                for a, b in ((u, v), (u, w), (v, w)):
                    key = (a, b) if a < b else (b, a)
                    edge_tri[key] += 1
    return triangles, edge_tri


def greedy_triangles(cluster_nodes, triangles_global):
    cluster_set = set(cluster_nodes)
    used_edges = set()
    covered_nodes = set()
    T_sel = 0
    for u, v, w in triangles_global:
        if u in cluster_set and v in cluster_set and w in cluster_set:
            se = [tuple(sorted((u, v))), tuple(sorted((u, w))), tuple(sorted((v, w)))]
            if any(e in used_edges for e in se):
                continue
            for e in se:
                used_edges.add(e)
            covered_nodes.update([u, v, w])
            T_sel += 1
    return T_sel, used_edges, covered_nodes


def bits_for_partition(G, clusters, triangles_global):
    # compute hybrid units then bits
    node_cluster = {}
    for cid, cl in enumerate(clusters):
        for v in cl:
            node_cluster[v] = cid
    total_units = 0
    Eset = {(u, v) if u < v else (v, u) for u, v in G.edges()}
    Elist = sorted(Eset)
    for cid, cluster in enumerate(clusters):
        cset = set(cluster)
        n_c = len(cset)
        internal_edges = [(u, v) for (u, v) in Elist if u in cset and v in cset]
        m_c = len(internal_edges)
        T_sel, used_edges, covered_nodes = greedy_triangles(cluster, triangles_global)
        m_rem = m_c - len(used_edges)
        n_rem = n_c - len(covered_nodes)
        cost_adj = n_c + m_c
        cost_tri = 3 * T_sel + (n_rem + m_rem)
        total_units += min(cost_adj, cost_tri)
    # inter-cluster edges
    inter_edges = [(u, v) for (u, v) in Elist if node_cluster.get(u) != node_cluster.get(v)]
    total_units += len(inter_edges)
    bits_per_id = math.ceil(math.log2(max(2, G.number_of_nodes())))
    bits_total = total_units * bits_per_id + 2 * bits_per_id
    return bits_total, total_units, len(inter_edges)


# ---------------- main pipeline ----------------
G = load_edge_list(edges_path)
if G is None:
    print("No edge file found at", edges_path, "- creating demo graph.")
    G = make_demo_graph()
else:
    print("Loaded edges from", edges_path)

n = G.number_of_nodes()
m = G.number_of_edges()
print("Graph: n =", n, ", m =", m)

nodes_list = sorted(G.nodes())
A = nx.to_numpy_array(G, nodelist=nodes_list)
np.fill_diagonal(A, 0.0)
A = (A + A.T) / 2.0

triangles_global, edge_tri_count = enumerate_triangles(G)
print("Total triangles in graph:", len(triangles_global))

# --- SVD embedding (linear GAE proxy) ---
max_dim = max(latent_dims)
# truncated SVD is more efficient for larger graphs; try it, otherwise fallback to numpy SVD
try:
    svd = TruncatedSVD(n_components=min(max_dim, A.shape[0] - 1), random_state=random_seed)
    Z_full = svd.fit_transform(A)  # shape n x d
except Exception:
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    D = min(max_dim, U.shape[1])
    Z_full = U[:, :D] * np.sqrt(np.maximum(S[:D], 1e-12))

# optional 2D viz
pca = PCA(n_components=2)
Z_vis = pca.fit_transform(Z_full)

results = []
for d in latent_dims:
    Z = Z_full[:, :d]
    for k in cluster_nums:
        if k > n:
            continue
        km = KMeans(n_clusters=k, random_state=random_seed, n_init=int(n_init_kmeans))
        labels = km.fit_predict(Z)
        clusters = [[nodes_list[i] for i, lbl in enumerate(labels) if lbl == c] for c in range(k)]
        bits_total, units, inter = bits_for_partition(G, clusters, triangles_global)
        results.append(
            {
                "d": d,
                "k": k,
                "bits": bits_total,
                "units": units,
                "inter": inter,
                "clusters": clusters,
            }
        )
        print(f"d={d} k={k} -> bits={bits_total}, units={units}, inter={inter}")

# --- plots ---
plt.figure(figsize=(10, 4))
for d in latent_dims:
    ks = [r["k"] for r in results if r["d"] == d]
    bits = [r["bits"] for r in results if r["d"] == d]
    if ks:
        plt.plot(ks, bits, marker="o", label=f"d={d}")
plt.xlabel("Number of clusters k")
plt.ylabel("Bits needed (hybrid metric)")
plt.title("Bits vs number of clusters (SVD-GAE proxy + k-means)")
plt.legend()
plt.grid(True)
plt.show()

best = min(results, key=lambda r: r["bits"])
print("Best configuration (by bits): d =", best["d"], "k =", best["k"], "bits =", best["bits"])
print("Cluster sizes:", [len(c) for c in best["clusters"]], "inter edges:", best["inter"])

# visualize best clustering
best_labels = np.zeros(n, dtype=int)
for cid, cl in enumerate(best["clusters"]):
    for v in cl:
        best_labels[nodes_list.index(v)] = cid
plt.figure(figsize=(6, 5))
for cid in range(best["k"]):
    pts = Z_vis[best_labels == cid]
    plt.scatter(pts[:, 0], pts[:, 1], s=12, label=f"C{cid}")
plt.title(f"Best clustering (d={best['d']}, k={best['k']}) PCA visualization")
plt.legend(markerscale=2, fontsize=8)
plt.show()

# save results to CSV for later analysis
import csv

out_csv = "gae_svd_bits_results.csv"
with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["d", "k", "bits", "units", "inter"])
    writer.writeheader()
    for r in results:
        writer.writerow(
            {"d": r["d"], "k": r["k"], "bits": r["bits"], "units": r["units"], "inter": r["inter"]}
        )
print("Wrote results to", out_csv)
