# cluster_choice_encoding.py
# compares adjacency-list vs triplet encoding per-cluster and chooses the cheaper per-cluster option

import math
from collections import defaultdict
import networkx as nx
import markov_clustering as mc
import numpy as np
from scipy.sparse import csr_matrix

# ---------- CONFIG ----------
edges_file = "data/test.edges"
inflation = 2.0
leiden_resolution = 1.0
seed = 1
# ----------------------------

# 1) Read graph
G = nx.read_edgelist(edges_file, nodetype=int)
n = G.number_of_nodes()
# use unique undirected edges
Elist = sorted({(u, v) if u < v else (v, u) for u, v in G.edges()})
m = len(Elist)
print(f"Graph: n={n} nodes, m={m} edges")

# quick degree info
deg = dict(G.degree())
isolated_nodes = [v for v, d in deg.items() if d == 0]
print(f"Isolated nodes: {len(isolated_nodes)}")

# mapping edge -> id (1-based)
edge_map = {e: idx + 1 for idx, e in enumerate(Elist)}

# adjacency sets for fast intersection
adj = {u: set(G[u]) for u in G.nodes()}

# 2) Enumerate triangles (u < v < w)
triangles = []
for u in sorted(G.nodes()):
    Nu = [v for v in adj[u] if v > u]
    if not Nu:
        continue
    for i, v in enumerate(Nu):
        Nv = [x for x in adj[v] if x > v]
        common = set(Nu[i + 1 :]).intersection(Nv)
        for w in sorted(common):
            triangles.append((u, v, w))

T_all = len(triangles)
print(f"Total triangles enumerated: {T_all}")
if T_all == 0:
    print("No triangles found (no triangle-based gains possible).")

# precompute tri -> edge ids
tri_edge_ids = []
for u, v, w in triangles:
    e1 = edge_map[(u, v) if u < v else (v, u)]
    e2 = edge_map[(u, w) if u < w else (w, u)]
    e3 = edge_map[(v, w) if v < w else (w, v)]
    tri_edge_ids.append((e1, e2, e3))

# compute per-edge triangle counts (used in scoring)
edge_tri_count = [0] * (m + 1)
for e1, e2, e3 in tri_edge_ids:
    edge_tri_count[e1] += 1
    edge_tri_count[e2] += 1
    edge_tri_count[e3] += 1


# helper: greedy select edge-disjoint triangles from a list of triangle indices
def greedy_select_triangles(tri_indices, tri_edge_ids_local, edge_tri_count_local, used_edge):
    # score triangles by sum(edgeTriCount)
    scores = [
        (i, sum(edge_tri_count_local[ei] for ei in tri_edge_ids_local[i])) for i in tri_indices
    ]
    scores.sort(key=lambda x: x[1])  # ascending => prefer more disjoint
    selected = []
    for i, sc in scores:
        e1, e2, e3 = tri_edge_ids_local[i]
        if used_edge[e1] or used_edge[e2] or used_edge[e3]:
            continue
        selected.append(i)
        used_edge[e1] = used_edge[e2] = used_edge[e3] = True
    return selected


# 3) Cluster the graph with MCL
nodes_list = list(G.nodes())
A = nx.to_scipy_sparse_array(G, nodelist=nodes_list)  # adjacency in node order
A = csr_matrix(A)
result = mc.run_mcl(A, inflation=inflation)
clusters_idx = mc.get_clusters(result)  # indices into nodes_list
clusters = [[nodes_list[idx] for idx in c] for c in clusters_idx]
print(f"MCL found {len(clusters)} clusters; sizes = {[len(c) for c in clusters]}")

# build helper: node -> cluster id (each node should appear in exactly one cluster from MCL)
node_to_cluster = {}
for cid, cluster in enumerate(clusters):
    for v in cluster:
        node_to_cluster[v] = cid

# 4) For each cluster, compute:
#    - internal edges (both endpoints in cluster): list & count
#    - triangle indices completely inside cluster
cluster_tri_indices = defaultdict(list)
cluster_edges_set = defaultdict(set)
for t_idx, (u, v, w) in enumerate(triangles):
    cid_u = node_to_cluster.get(u, None)
    cid_v = node_to_cluster.get(v, None)
    cid_w = node_to_cluster.get(w, None)
    if cid_u is not None and cid_u == cid_v == cid_w:
        cluster_tri_indices[cid_u].append(t_idx)

# build per-cluster edge sets
for a, b in Elist:
    ca = node_to_cluster.get(a, None)
    cb = node_to_cluster.get(b, None)
    if ca is not None and cb is not None and ca == cb:
        cluster_edges_set[ca].add((a, b))

# 5) For each cluster: run greedy selection inside cluster (edge-disjoint)
used_edge_global = [False] * (m + 1)  # track global coverage if triangles are chosen
cluster_choice = {}  # cid -> dict with info & chosen option
for cid, cluster in enumerate(clusters):
    nodes_in_c = set(cluster)
    n_c = len(nodes_in_c)
    E_c = sorted(cluster_edges_set[cid]) if cid in cluster_edges_set else []
    m_c = len(E_c)

    tri_idx_list = cluster_tri_indices.get(cid, [])
    if not tri_idx_list:
        # no triangles inside cluster -> adjacency-list is the only option
        cluster_choice[cid] = {
            "n_c": n_c,
            "m_c": m_c,
            "T_sel": 0,
            "covered_edges": set(),
            "cost_adj": (n_c + m_c),  # in units of bits_per_id (multiply later)
            "cost_tri": float("inf"),
            "chosen": "adj",
        }
        continue

    # greedy selection inside this cluster (will mark used edges in a copy, we don't want to contaminate other clusters)
    used_edge_local = used_edge_global[
        :
    ]  # local copy to prevent early conflicts between clusters during selection
    selected_local = greedy_select_triangles(
        tri_idx_list, tri_edge_ids, edge_tri_count, used_edge_local
    )
    # compute covered edges set from selected triangles in this cluster
    covered_edges = set()
    for t_idx in selected_local:
        eids = tri_edge_ids[t_idx]
        # convert edge ids back to canonical edge tuples
        for eid in eids:
            a, b = Elist[eid - 1]  # Elist indexed 0..m-1; eid is 1-based
            covered_edges.add((a, b))

    T_sel = len(selected_local)

    remaining_edges = set(E_c) - covered_edges
    m_remaining_internal = len(remaining_edges)

    m_covered = len(covered_edges)
    m_remaining_internal = max(0, m_c - m_covered)

    # compute number of nodes that still have degree >= 1 in the remaining internal subgraph
    # i.e., nodes that appear in at least one remaining internal edge
    nodes_with_remaining_degree = set()
    for u, v in remaining_edges:
        nodes_with_remaining_degree.add(u)
        nodes_with_remaining_degree.add(v)
    n_remaining_internal = len(nodes_with_remaining_degree)

    # compute costs (units of IDs; multiply by bits_per_id later)
    cost_adj = n_c + m_c  # adjacency-list for cluster
    cost_tri = (3 * T_sel) + m_remaining_internal + n_remaining_internal
    # cost_tri = (3 * T_sel + 2 * m_remaining_internal)  # triangles + remaining internal edges

    # store (do NOT yet commit used_edge_global markings; we'll mark only for clusters that choose triangle option)
    cluster_choice[cid] = {
        "n_c": n_c,
        "m_c": m_c,
        "T_sel": T_sel,
        "covered_edges": covered_edges,
        "cost_adj": cost_adj,
        "cost_tri": cost_tri,
        "chosen": "tri" if cost_tri < cost_adj else "adj",
    }

# 6) Now form the final hybrid: for clusters that chose 'tri', mark their covered edges as used; for clusters that chose 'adj', we do nothing
covered_edges_all = set()
for cid, info in cluster_choice.items():
    if info["chosen"] == "tri":
        covered_edges_all |= info["covered_edges"]

# 7) Count inter-cluster edges (edges whose endpoints are in different clusters)
inter_edges = []
for a, b in Elist:
    ca = node_to_cluster.get(a, None)
    cb = node_to_cluster.get(b, None)
    if ca is None or cb is None:
        # (in practice with MCL all nodes get a cluster; but keep safe)
        inter_edges.append((a, b))
    elif ca != cb:
        inter_edges.append((a, b))

m_inter = len(inter_edges)

# 8) Compute final bits:
bits_per_id = math.ceil(math.log2(n)) if n > 1 else 1

# sum per-cluster chosen costs (units of IDs)
sum_cluster_units = 0
for cid, info in cluster_choice.items():
    chosen = info["chosen"]
    sum_cluster_units += info["cost_tri"] if chosen == "tri" else info["cost_adj"]

# inter-cluster edges are stored as pairs -> 2 * m_inter units
units_inter = 2 * m_inter

# total units (IDs) = cluster-chosen units + inter-cluster pair units
total_units = sum_cluster_units + units_inter

# convert to bits and add a global header (2 * bits_per_id)
bits_cluster_decision = total_units * bits_per_id + 2 * bits_per_id

# for comparison compute global adjacency-list baseline and global triplet-only (greedy across whole graph)
bits_adjlist = (n + m) * bits_per_id

# global greedy selection (recompute global greedy to be consistent)
used_edge_global2 = [False] * (m + 1)
all_tri_indices = list(range(len(triangles)))
selected_global_idx = greedy_select_triangles(
    all_tri_indices, tri_edge_ids, edge_tri_count, used_edge_global2
)
T_global = len(selected_global_idx)
edges_covered_global = 3 * T_global
m_remaining_global = max(0, m - edges_covered_global)
bits_global_triplet = (3 * T_global + 2 * m_remaining_global) * bits_per_id + 2 * bits_per_id

# 9) Print results
import math

print("\n--- Per-cluster choices summary ---")
for cid, info in cluster_choice.items():
    # ensure integer casting for integer-like fields
    n_c = int(info["n_c"])
    m_c = int(info["m_c"])
    T_sel = int(info["T_sel"])

    # cost_adj should be integer-like; cast to int
    cost_adj = int(info["cost_adj"])

    # cost_tri may be float('inf'); handle it nicely
    cost_tri = info["cost_tri"]
    if math.isinf(cost_tri):
        cost_tri_str = "inf"
    else:
        cost_tri_str = f"{int(cost_tri):3d}"

    print(
        f"Cluster {cid:2d} size {n_c:2d}, m={m_c:2d}, T_sel={T_sel:2d}, cost_adj={cost_adj:3d}, cost_tri={cost_tri_str} => chosen={info['chosen']}"
    )

print("\nCounts:")
print(f"Inter-cluster edges (pairs): {m_inter}")
print(f"Total units (IDs) selected across clusters + inter-cluster pairs: {total_units}")
print(f"bits_per_id = {bits_per_id}")

print("\n--- Encoding bits ---")
print(f"Adjacency-list baseline     : {bits_adjlist} bits ({bits_adjlist/8/1000:.3f} KB)")
print(
    f"Global triplet-only         : {bits_global_triplet} bits ({bits_global_triplet/8/1000:.3f} KB)  (T_global={T_global})"
)
print(
    f"Cluster-decision hybrid    : {bits_cluster_decision} bits ({bits_cluster_decision/8/1000:.3f} KB)"
)

# optional: show a few triangles chosen in clusters that selected 'tri'
print("\nExample cluster-triangles (first clusters that chose 'tri'):")
printed = 0
for cid, info in cluster_choice.items():
    if info["chosen"] == "tri" and info["T_sel"] > 0:
        # recover triangle node tuples from covered edges may be tricky; instead print triangles inside cluster up to few
        t_idxs = cluster_tri_indices.get(cid, [])[:5]
        print(f" cluster {cid}: sample triangle indices {t_idxs}")
        printed += 1
    if printed >= 5:
        break
