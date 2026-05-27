import math
from collections import defaultdict


edges_file = "data/soc-themarker.edges"


# 1. Read edges file and initialization
# The file is assumed to have two integers per row: "u v"
edges = []
with open(edges_file, "r") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        u = int(parts[0])
        v = int(parts[1])
        edges.append((u, v))

# number of nodes (assumes nodes are labeled 1..N possibly with gaps)
n = max(max(u, v) for u, v in edges)
# initialize adjacency list: index 1..n, so create n+1 entries and ignore index 0
adj = [set() for _ in range(n + 1)]


# 2. Build adjacency list from edge list
for u, v in edges:
    if u == v:
        continue
    adj[u].add(v)
    adj[v].add(u)

# convert neighbor sets to sorted lists (like MATLAB unique + sort)
for i in range(1, n + 1):
    adj[i] = sorted(adj[i])

# 3. Compute degrees and number of edges
degrees = [0] * (n + 1)
for i in range(1, n + 1):
    degrees[i] = len(adj[i])

# number of undirected edges (unique)
# a reliable way: count neighbors with j > i (as in MATLAB commented code)
m = 0
for i in range(1, n + 1):
    for j in adj[i]:
        if j > i:
            m += 1

print(f"Graph: n = {n} nodes, m = {m} edges")

# 4. Greedy node-disjoint triangle detection
used = [False] * (n + 1)  # mark nodes already used in a triangle
triangles = []  # list of selected triangles (each as tuple (u,v,w))

# process nodes in increasing degree (MATLAB: [~, order] = sort(degrees))
# create list of nodes [1..n] and sort by degrees
order = sorted(range(1, n + 1), key=lambda x: degrees[x])

for idx in order:
    u = idx
    if used[u] or degrees[u] < 2:
        continue

    Nu = adj[u]  # sorted neighbor list
    # iterate through neighbors
    for v in Nu:
        if used[v] or degrees[v] < 2:
            continue

        # common neighbors of u and v (fast intersection of sorted lists using set)
        # we want candidates w such that w not used yet
        # use set intersection then filter by unused and ensure it's a list
        common = sorted(set(Nu).intersection(adj[v]))
        # remove used nodes
        common = [w for w in common if not used[w]]

        if len(common) == 0:
            continue

        w = common[0]  # choose first common neighbor (like MATLAB common(1))
        tri = tuple(sorted((u, v, w)))
        triangles.append(tri)
        used[u] = True
        used[v] = True
        used[w] = True
        break  # break inner loop and continue to next node

T = len(triangles)
edgesCovered = 3 * T
mRemaining = max(0, m - edgesCovered)

print(f"Triangles found: {T} (covering {edgesCovered} edges)")

# 5. Encoding cost comparison (fixed-length log encoding)
bitsPerID = math.ceil(math.log2(n)) if n > 1 else 1

# Original adjacency-list encoding (as in your MATLAB code)
bitsAdjList = (n + m) * bitsPerID

# Triangle + remaining-edge encoding
bitsTriangle = (3 * T) * bitsPerID
bitsRemaining = (2 * mRemaining) * bitsPerID
bitsNewTotal = bitsTriangle + bitsRemaining + 2 * bitsPerID  # header

print("\nEncoding cost comparison:")
print(f"Adjacency-list bits: {bitsAdjList} ({bitsAdjList/8/1000:.2f} KB)")
print(f"Triangle-based bits: {bitsNewTotal} ({bitsNewTotal/8/1000:.2f} KB)")
print(f"Compression ratio (new / old): {bitsNewTotal / bitsAdjList:.4f}")

# optional: print counts only (as you requested earlier)
print("\nTriangle summary:")
print(f"  Total triangles selected by method: {T}")
