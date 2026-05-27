# full_mcl_benchmark.py

import math
import networkx as nx
import markov_clustering as mc
import numpy as np
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
edges_file = "data/soc-hamsterster.edges"
inflation_values = [1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
# ----------------------------------------

# 1) Load graph
G = nx.read_edgelist(edges_file, nodetype=int)
n = G.number_of_nodes()
Elist = sorted({(u, v) if u < v else (v, u) for u, v in G.edges()})
m = len(Elist)

print(f"Graph: n={n}, m={m}")

bits_per_id = math.ceil(math.log2(n)) if n > 1 else 1
baseline_bits = (n + m) * bits_per_id

print("Baseline adjacency-list bits:", baseline_bits)

# Build adjacency sets
adj = {u: set(G[u]) for u in G.nodes()}

# Enumerate all triangles globally once
triangles = []
for u in sorted(G.nodes()):
    Nu = [v for v in adj[u] if v > u]
    for i, v in enumerate(Nu):
        Nv = [x for x in adj[v] if x > v]
        common = set(Nu[i + 1 :]).intersection(Nv)
        for w in sorted(common):
            triangles.append((u, v, w))

print("Total triangles:", len(triangles))


# Helper: greedy edge-disjoint triangle selection
def greedy_triangles(cluster_nodes):
    cluster_set = set(cluster_nodes)
    used_edges = set()
    covered_nodes = set()
    T_sel = 0

    for u, v, w in triangles:
        if u in cluster_set and v in cluster_set and w in cluster_set:
            edges_trip = [(u, v), (u, w), (v, w)]
            if any(tuple(sorted(e)) in used_edges for e in edges_trip):
                continue
            for e in edges_trip:
                used_edges.add(tuple(sorted(e)))
            covered_nodes.update([u, v, w])
            T_sel += 1

    return T_sel, used_edges, covered_nodes


# Prepare adjacency matrix for MCL
nodes_list = list(G.nodes())
A = nx.to_scipy_sparse_array(G, nodelist=nodes_list)
A = csr_matrix(A)

# Benchmark storage
infl_list = []
cluster_counts = []
bits_cluster_list = []
bits_global_triplet_list = []

# ---------------- BENCHMARK LOOP ----------------
for inflation in inflation_values:
    result = mc.run_mcl(A, inflation=inflation)
    clusters_idx = mc.get_clusters(result)
    clusters = [[nodes_list[idx] for idx in c] for c in clusters_idx]

    node_cluster = {}
    for cid, cl in enumerate(clusters):
        for v in cl:
            node_cluster[v] = cid

    total_units = 0
    inter_edges = []

    # per-cluster cost decision
    for cid, cluster in enumerate(clusters):
        cluster_set = set(cluster)
        n_c = len(cluster_set)

        # internal edges
        internal_edges = [(u, v) for (u, v) in Elist if u in cluster_set and v in cluster_set]
        m_c = len(internal_edges)

        # greedy triangle selection inside cluster
        T_sel, covered_edges, covered_nodes = greedy_triangles(cluster)

        m_rem = m_c - len(covered_edges)
        n_rem = n_c - len(covered_nodes)

        cost_adj = n_c + m_c
        cost_tri = 3 * T_sel + (n_rem + m_rem)

        total_units += min(cost_adj, cost_tri)

    # count inter-cluster edges
    for u, v in Elist:
        if node_cluster.get(u) != node_cluster.get(v):
            inter_edges.append((u, v))

    m_inter = len(inter_edges)
    total_units += m_inter

    bits_cluster = total_units * bits_per_id + 2 * bits_per_id

    # also compute global triplet-only
    T_global, covered_global, covered_nodes_global = greedy_triangles(G.nodes())
    m_rem_global = m - len(covered_global)
    n_rem_global = n - len(covered_nodes_global)
    units_global = 3 * T_global + (n_rem_global + m_rem_global)
    bits_global = units_global * bits_per_id + 2 * bits_per_id

    infl_list.append(inflation)
    cluster_counts.append(len(clusters))
    bits_cluster_list.append(bits_cluster)
    bits_global_triplet_list.append(bits_global)

    print(f"inflation={inflation:.2f}, clusters={len(clusters)}, bits_cluster={bits_cluster}")

# ---------------- PLOTTING ----------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(infl_list, cluster_counts, marker="o")
plt.xlabel("Inflation")
plt.ylabel("Number of Clusters")
plt.title("Inflation vs Cluster Count")

plt.subplot(1, 3, 2)
plt.plot(infl_list, bits_cluster_list, marker="o", label="Cluster Hybrid")
plt.plot(infl_list, bits_global_triplet_list, marker="x", linestyle="--", label="Global Triplet")
plt.axhline(y=baseline_bits, color="r", linestyle=":", label="Adj List")
plt.xlabel("Inflation")
plt.ylabel("Bits Needed")
plt.title("Inflation vs Bits")
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(cluster_counts, bits_cluster_list, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Bits Needed")
plt.title("Clusters vs Bits")

plt.tight_layout()
plt.show()
