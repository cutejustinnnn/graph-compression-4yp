# simple_mcl.py
import networkx as nx
import markov_clustering as mc
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix

# ---------- CONFIG ----------
edges_file = "data/soc-anybeat.edges"
inflation = 2.0  # controls cluster granularity
# ----------------------------

# 1) Read edges
G = nx.read_edgelist(edges_file, nodetype=int)

print(f"Graph: n={G.number_of_nodes()} nodes, m={G.number_of_edges()} edges")


# after reading G and computing matrix
nodes_list = list(G.nodes())  # mapping: matrix index -> node label
matrix = nx.to_scipy_sparse_array(G, nodelist=nodes_list)
matrix = csr_matrix(matrix)

# run MCL (same as before)
result = mc.run_mcl(matrix, inflation=inflation)
clusters = mc.get_clusters(result)


# 2) Convert to adjacency matrix (sparse)
# matrix = nx.to_scipy_sparse_array(G)
# matrix = csr_matrix(matrix)

# 3) Run MCL
# result = mc.run_mcl(matrix, inflation=inflation)
# clusters = mc.get_clusters(result)

# print(f"MCL found {len(clusters)} clusters")


# Print cluster sizes
for i, c in enumerate(clusters):
    print(f"Cluster {i}: size {len(c)}")

# 4) Plot clusters
# pos = nx.spring_layout(G, seed=42)

# plt.figure(figsize=(7,6))

colors = plt.cm.tab20(np.linspace(0, 1, len(clusters)))

# for i, cluster in enumerate(clusters):
#   nodes = list(cluster)
#  nx.draw_networkx_nodes(G, pos,
#                        nodelist=nodes,
#                       node_color=[colors[i]],
#                      node_size=400)


# compute layout (pos keys are node labels)
pos = nx.spring_layout(G, seed=42)

# draw — convert indices -> labels
for i, cluster in enumerate(clusters):
    # cluster is a tuple/list of matrix indices; map to actual node IDs:
    nodes = [nodes_list[idx] for idx in cluster]
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=[colors[i]], node_size=400)


nx.draw_networkx_edges(G, pos, alpha=0.5)
nx.draw_networkx_labels(G, pos)

plt.title(f"MCL Clustering (inflation={inflation})")
plt.axis("off")
plt.show()
