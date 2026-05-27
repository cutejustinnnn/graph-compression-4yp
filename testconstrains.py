# constrained_mcl_benchmark.py
import math
import networkx as nx
import markov_clustering as mc
import numpy as np
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
from collections import defaultdict

# ---------------- CONFIG ----------------
edges_file = "data/soc-hamsterster.edges"
inflation_values = [1.2, 1.5, 1.8, 2.0, 2.5, 3.0]

# NEW: constraints to apply after clustering
max_clusters = 50  # set None to disable maximum cluster number constraint
min_cluster_size = 8  # set None to disable minimum cluster size constraint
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


# Helper: greedy edge-disjoint triangle selection (same as before)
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


# ---------------- New helper: merge_small_clusters_by_edges ----------------
def merge_small_clusters_by_edges(G, clusters, max_clusters=None, min_size=None):
    """
    Merge small clusters until len(clusters) <= max_clusters (if set)
    and each cluster has size >= min_size (if set).
    Merge rule: repeatedly pick smallest cluster and merge into neighbor with most inter-edges.
    """
    # convert to list-of-sets
    clusters = [set(c) for c in clusters if len(c) > 0]

    # quick map node->cluster idx
    def rebuild_node2cid(clusters):
        node2cid = {}
        for cid, c in enumerate(clusters):
            for v in c:
                node2cid[v] = cid
        return node2cid

    node2cid = rebuild_node2cid(clusters)

    def inter_counts():
        inter = defaultdict(int)
        for u, v in G.edges():
            cu = node2cid.get(u)
            cv = node2cid.get(v)
            if cu is None or cv is None or cu == cv:
                continue
            a, b = (cu, cv) if cu < cv else (cv, cu)
            inter[(a, b)] += 1
        return inter

    # loop until constraints satisfied
    while True:
        C = len(clusters)
        if C == 0:
            break
        cond_max = (max_clusters is None) or (C <= max_clusters)
        cond_min = True
        if min_size is not None:
            cond_min = all(len(c) >= min_size for c in clusters)
        if cond_max and cond_min:
            break

        # find smallest cluster index
        sizes = [len(c) for c in clusters]
        smallest_idx = min(range(len(sizes)), key=lambda i: (sizes[i], i))
        smallest = clusters[smallest_idx]

        # compute inter-cluster edge counts
        inter = inter_counts()

        # find neighbor cluster with max connection to smallest
        best_neighbor = None
        best_count = -1
        for (a, b), cnt in inter.items():
            if a == smallest_idx:
                cand = b
            elif b == smallest_idx:
                cand = a
            else:
                continue
            if cnt > best_count:
                best_count = cnt
                best_neighbor = cand

        if best_neighbor is None:
            # no neighbor edges: merge into the largest cluster as fallback
            largest_idx = max(range(len(sizes)), key=lambda i: (sizes[i], -i))
            if largest_idx == smallest_idx and len(clusters) > 1:
                # pick next largest if same
                candidates = [i for i in range(len(sizes)) if i != smallest_idx]
                largest_idx = max(candidates, key=lambda i: (sizes[i], -i))
            target_idx = largest_idx
        else:
            target_idx = best_neighbor

        # merge smallest into target
        if target_idx == smallest_idx:
            # cannot merge, break
            break

        clusters[target_idx] |= clusters[smallest_idx]
        del clusters[smallest_idx]

        # rebuild node mapping
        node2cid = rebuild_node2cid(clusters)

    # return list-of-sorted-lists
    return [sorted(list(c)) for c in clusters]


# ---------------------------------------------------------------------------

# Prepare adjacency matrix for MCL
nodes_list = list(G.nodes())
A = nx.to_scipy_sparse_array(G, nodelist=nodes_list)
A = csr_matrix(A)

# Benchmark storage arrays (before & after merging)
infl_list = []
cluster_counts_before = []
cluster_counts_after = []
bits_cluster_before = []
bits_cluster_after = []
bits_global_triplet_list = []

# ---------------- BENCHMARK LOOP ----------------
for inflation in inflation_values:
    result = mc.run_mcl(A, inflation=inflation)
    clusters_idx = mc.get_clusters(result)
    clusters = [[nodes_list[idx] for idx in c] for c in clusters_idx]

    # ---------- compute BEFORE merging ----------
    node_cluster = {}
    for cid, cl in enumerate(clusters):
        for v in cl:
            node_cluster[v] = cid

    total_units_before = 0
    for cid, cluster in enumerate(clusters):
        cluster_set = set(cluster)
        n_c = len(cluster_set)
        internal_edges = [(u, v) for (u, v) in Elist if u in cluster_set and v in cluster_set]
        m_c = len(internal_edges)
        T_sel, covered_edges, covered_nodes = greedy_triangles(cluster)
        m_rem = m_c - len(covered_edges)
        n_rem = n_c - len(covered_nodes)
        cost_adj = n_c + m_c
        cost_tri = 3 * T_sel + (n_rem + m_rem)
        total_units_before += min(cost_adj, cost_tri)

    # inter-cluster edges before
    inter_edges_before = [(u, v) for (u, v) in Elist if node_cluster.get(u) != node_cluster.get(v)]
    m_inter_before = len(inter_edges_before)
    total_units_before += m_inter_before
    bits_before = total_units_before * bits_per_id + 2 * bits_per_id

    # ---------- apply merging constraints ----------
    clusters_merged = merge_small_clusters_by_edges(
        G, clusters, max_clusters=max_clusters, min_size=min_cluster_size
    )

    # ---------- compute AFTER merging ----------
    node_cluster_after = {}
    for cid, cl in enumerate(clusters_merged):
        for v in cl:
            node_cluster_after[v] = cid

    total_units_after = 0
    for cid, cluster in enumerate(clusters_merged):
        cluster_set = set(cluster)
        n_c = len(cluster_set)
        internal_edges = [(u, v) for (u, v) in Elist if u in cluster_set and v in cluster_set]
        m_c = len(internal_edges)
        T_sel, covered_edges, covered_nodes = greedy_triangles(cluster)
        m_rem = m_c - len(covered_edges)
        n_rem = n_c - len(covered_nodes)
        cost_adj = n_c + m_c
        cost_tri = 3 * T_sel + (n_rem + m_rem)
        total_units_after += min(cost_adj, cost_tri)

    # inter-cluster edges after
    inter_edges_after = [
        (u, v) for (u, v) in Elist if node_cluster_after.get(u) != node_cluster_after.get(v)
    ]
    m_inter_after = len(inter_edges_after)
    total_units_after += m_inter_after
    bits_after = total_units_after * bits_per_id + 2 * bits_per_id

    # also compute global triplet-only (unchanged)
    T_global, covered_global, covered_nodes_global = greedy_triangles(G.nodes())
    m_rem_global = m - len(covered_global)
    n_rem_global = n - len(covered_nodes_global)
    units_global = 3 * T_global + (n_rem_global + m_rem_global)
    bits_global = units_global * bits_per_id + 2 * bits_per_id

    # record
    infl_list.append(inflation)
    cluster_counts_before.append(len(clusters))
    cluster_counts_after.append(len(clusters_merged))
    bits_cluster_before.append(bits_before)
    bits_cluster_after.append(bits_after)
    bits_global_triplet_list.append(bits_global)

    print(
        f"inflation={inflation:.2f}: before clusters={len(clusters)}, after clusters={len(clusters_merged)}, bits_before={bits_before}, bits_after={bits_after}"
    )

# ---------------- PLOTTING ----------------
plt.figure(figsize=(14, 5))

# subplot 1: Inflation vs number of clusters (before & after)
plt.subplot(1, 3, 1)
plt.plot(infl_list, cluster_counts_before, marker="o", label="before")
plt.plot(infl_list, cluster_counts_after, marker="x", label="after (constrained)")
plt.xlabel("Inflation")
plt.ylabel("Number of Clusters")
plt.title("Inflation vs Cluster Count")
plt.legend()

# subplot 2: Inflation vs bits (before & after)
plt.subplot(1, 3, 2)
plt.plot(infl_list, bits_cluster_before, marker="o", label="before (cluster hybrid)")
plt.plot(infl_list, bits_cluster_after, marker="x", label="after (constrained hybrid)")
plt.plot(infl_list, bits_global_triplet_list, marker="s", linestyle="--", label="global triplet")
plt.axhline(y=baseline_bits, color="r", linestyle=":", label="Adj List (baseline)")
plt.xlabel("Inflation")
plt.ylabel("Bits Needed")
plt.title("Inflation vs Bits")
plt.legend()

# subplot 3: Number of clusters vs bits (after)
plt.subplot(1, 3, 3)
plt.plot(cluster_counts_before, bits_cluster_before, marker="o", alpha=0.6, label="before")
plt.plot(
    cluster_counts_after, bits_cluster_after, marker="x", alpha=0.9, label="after (constrained)"
)
plt.xlabel("Number of Clusters")
plt.ylabel("Bits Needed")
plt.title("Clusters vs Bits")
plt.legend()

plt.tight_layout()
plt.show()
