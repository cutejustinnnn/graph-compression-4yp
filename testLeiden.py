# simple_leiden.py
# minimal example: read edges, run Leiden, plot communities

import math
import matplotlib.pyplot as plt

# minimal requirements:
# pip install python-igraph leidenalg matplotlib

import igraph as ig
import leidenalg

# ---------- CONFIG ----------
edges_file = "data/test.edges"
output_image = "results/test_leiden.png"
seed = 1
resolution = 1.0
# ----------------------------

# 1) Read edges (handles "1 2" or "1,2")
edges = []
with open(edges_file, "r") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.replace(",", " ")
        parts = line.split()
        if len(parts) < 2:
            continue
        u, v = int(parts[0]), int(parts[1])
        if u != v:
            edges.append((u - 1, v - 1))  # convert to 0-based

if not edges:
    raise SystemExit("No edges read.")

# 2) Build igraph Graph
max_node = max(max(u, v) for u, v in edges)
g = ig.Graph(n=max_node + 1, edges=edges, directed=False)
g.simplify(multiple=True, loops=True)

print(f"Graph: n={g.vcount()} nodes, m={g.ecount()} edges")

# 3) Run Leiden (modularity partition)
import leidenalg as la

partition = la.find_partition(
    g, la.RBConfigurationVertexPartition, resolution_parameter=resolution, seed=seed
)
print(f"Leiden found {len(partition)} communities")

# partition = leidenalg.find_partition(g,
# leidenalg.ModularityVertexPartition,
# resolution_parameter=resolution,
# seed=seed)

# print(f"Leiden found {len(partition)} communities")

# 4) Prepare plotting data (simple layout + colors)
# layout = g.layout_fruchterman_reingold(seed=seed)

import random, numpy as np

random.seed(seed)
np.random.seed(seed)

try:
    layout = g.layout_fruchterman_reingold()  # DON'T pass seed here
except Exception as e:
    # fall back to a different layout if FR fails
    print("fruchterman_reingold failed:", e)
    layout = g.layout_kamada_kawai()
xs = [p[0] for p in layout]
ys = [p[1] for p in layout]

membership = [None] * g.vcount()
for cid, comm in enumerate(partition):
    for v in comm:
        membership[v] = cid

# color map (re-use matplotlib tab20)
import matplotlib.cm as cm

cmap = cm.get_cmap("tab20")
colors = [cmap(m % cmap.N) for m in membership]

# node sizes ~ degree
deg = g.degree()
sizes = [4 + 6 * math.sqrt(d) for d in deg]

# 5) Plot
plt.figure(figsize=(7, 6))
# edges
for e in g.es:
    a, b = e.tuple
    plt.plot([xs[a], xs[b]], [ys[a], ys[b]], color="#bbb", linewidth=0.6, zorder=1)
# nodes
plt.scatter(xs, ys, s=sizes, c=colors, edgecolor="k", linewidth=0.3, zorder=2)
plt.title(f"Leiden communities ({len(partition)} groups)")
plt.axis("off")
plt.tight_layout()
plt.savefig(output_image, dpi=150)
print("Saved plot:", output_image)
plt.show()
