# graph_entropy_simple.py
import sys, math

# ---------------------------
# change this if you want a hard-coded filename
# filename = 'soc-delicious.mtx'
# ---------------------------
if len(sys.argv) < 2:
    print("Usage: python graph_entropy_simple.py <edges_or_mtx_file>")
    sys.exit(1)
filename = sys.argv[1]

# --- Read edges robustly (handle .edges and .mtx) ---
edges = []  # list of (u, v) pairs, integers
first_numeric_seen = False

with open(filename, "r") as f:
    for raw in f:
        line = raw.strip()
        if not line:
            continue
        # skip comment lines (Matrix Market uses '%' for comments)
        if line[0] == "%":
            continue
        parts = line.split()
        # keep only tokens that look like integers
        nums = []
        for p in parts:
            try:
                # allow ints like "1" or "42"
                nums.append(int(p))
            except:
                pass
        if not nums:
            continue
        if not first_numeric_seen:
            first_numeric_seen = True
            # heuristic: if first numeric line has 3 or more integers,
            # it's likely the MatrixMarket size header -> skip it
            if len(nums) >= 3:
                continue
        if len(nums) >= 2:
            edges.append((nums[0], nums[1]))

if len(edges) == 0:
    print("No edges parsed from file.")
    sys.exit(1)

# --- Compute unique node ids and node indexing ---
# nodes may be arbitrary ints (1-based usually). We'll work with the raw ids.
all_nodes = set()
for u, v in edges:
    all_nodes.add(u)
    all_nodes.add(v)

# map node id -> index 0..n-1 (not strictly necessary, but helpful)
node_list = sorted(all_nodes)
id_to_idx = {node_list[i]: i for i in range(len(node_list))}
n = len(node_list)  # number of unique nodes
ne = len(edges)  # number of edge lines parsed

# --- Compute degree of each node (undirected) ---
degrees = [0] * n
for u, v in edges:
    iu = id_to_idx[u]
    iv = id_to_idx[v]
    # increment degree (undirected)
    degrees[iu] += 1
    degrees[iv] += 1

# --- Degree distribution (unique degrees and counts) ---
# build map degree -> count
deg_count = {}
for d in degrees:
    deg_count[d] = deg_count.get(d, 0) + 1

unique_degs = sorted(deg_count.keys())
counts = [deg_count[d] for d in unique_degs]
total_nodes_counted = sum(counts)  # should equal n

# pm = probability mass (frequency) of each degree
pm = [c / total_nodes_counted for c in counts]

# --- H(M): entropy of degree distribution (bits) ---
HM = 0.0
for p in pm:
    if p > 0:
        HM -= p * math.log2(p)

# --- H(N|m): for each distinct degree m compute sum(log2(n-m .. n-1)) - sum(log2(1..m)) ---
HNm = []
for m in unique_degs:
    if m == 0:
        HNm.append(0.0)
    else:
        # v1 = (n-m) .. (n-1)
        # v2 = 1 .. m
        # careful: if n-m <= 0, start at 1 to avoid log2(0)
        start_v1 = max(1, n - m)
        sum_log_v1 = 0.0
        for x in range(start_v1, n):
            sum_log_v1 += math.log2(x)
        sum_log_v2 = 0.0
        for x in range(1, m + 1):
            sum_log_v2 += math.log2(x)
        HNm.append(sum_log_v1 - sum_log_v2)

# --- sumH: sum H(N|m) over all nodes (i.e. count(m) * HNm(m)) ---
sumH = 0.0
for idx, m in enumerate(unique_degs):
    sumH += counts[idx] * HNm[idx]

# --- Log coding requirement (KB) ---
bits_per_node_id = math.ceil(math.log2(n)) if n > 1 else 1
log_coding_kb = 2 * ne * bits_per_node_id / 8 / 1000.0

# --- Neighbour list bound (KB) ---
neighbour_list_kb = sumH / 8 / 1000.0

# --- Compression ratio (higher > 1 is better) ---
compression_ratio = (2 * ne * bits_per_node_id) / sumH if sumH > 0 else float("inf")

# --- Print results (same outputs as your MATLAB script) ---
print(f"n (unique nodes): {n}")
print(f"ne (edges lines): {ne}")
print(f"H(M) (bits): {HM:.6f}")
print(f"Log coding (KB): {log_coding_kb:.6g}")
print(f"Neighbour list bound (KB): {neighbour_list_kb:.6g}")
print(f"Compression ratio (>1 is good): {compression_ratio:.4g}")
