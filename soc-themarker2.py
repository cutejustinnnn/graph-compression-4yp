# python_translation.py
import pandas as pd
import networkx as nx
import numpy as np
import math


edges_file = "data/soc-themarker.edges"

df = pd.read_csv(edges_file, sep=r"\s+", header=None, engine="python")
edges = df.values  # numpy array with shape (ne, 2)

G = nx.Graph()
G.add_edges_from(edges)

degrees = np.array([d for _, d in G.degree()])


n = len(np.unique(edges))
ne = edges.shape[0]

unique_degs, counts = np.unique(degrees, return_counts=True)
pm = counts / counts.sum()  # probability mass of each degree value


unique_degs = unique_degs.reshape(-1)
pm = pm.reshape(-1)

# H(m)
HM = -np.sum(pm * np.log2(pm + (pm == 0)))

# H(N|m)
HNm = np.zeros_like(unique_degs, dtype=float)

for idx, m in enumerate(unique_degs):
    m = int(m)
    if m == 0:
        HNm[idx] = 0.0
    else:
        sum_log_v1 = sum(math.log2(x) for x in range(max(1, n - m), n))  # avoid log2(0)
        sum_log_v2 = sum(math.log2(x) for x in range(1, m + 1))
        HNm[idx] = sum_log_v1 - sum_log_v2


deg_to_HNm = dict(zip(unique_degs, HNm))
sumH = sum(deg_to_HNm[d] for d in degrees)  # sum over nodes


bits_per_node_id = math.ceil(math.log2(n))
log_coding_kb = 2 * ne * bits_per_node_id / 8 / 1000

#  Neighbour list bound (KB) based on list entropy sumH
neighbour_list_kb = sumH / 8 / 1000

# Compression ratio (higher >1 is good)
compression_ratio = (2 * ne * bits_per_node_id) / (sumH if sumH != 0 else float("inf"))

# === Print results ===
print(f"n (unique nodes): {n}")
print(f"ne (edges): {ne}")
print(f"Entropy H(M) (bits): {HM:.6f}")
print(f"Log coding (KB): {log_coding_kb:.6g}")
print(f"Neighbour list bound (KB): {neighbour_list_kb:.6g}")
print(f"Compression ratio (>1 is good): {compression_ratio:.4g}")
