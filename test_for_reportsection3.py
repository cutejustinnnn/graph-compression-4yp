"""
test_for_reportsection3.py
==========================
Implements and compares two clustering objectives for graph compression:

  Original Leiden  →  J_CPM(P) = Σ_C [ e_C − γ · C(n_C, 2) ]

  Modified         →  J(P) = α · H_CPM(P)
                            + β · Σ_{C∈P} C̄(C)
                            − λ · B_cross(P)

where
  H_CPM(P)    = CPM quality  = Σ_C [e_C − γ · n_C(n_C−1)/2]
  C̄(C)        = average clustering coefficient of cluster C
  B_cross(P)  = number of inter-cluster edges (penalty term)
  α, β, λ    = weighting coefficients (see CONFIG block)

Experiments
-----------
  1. Resolution (γ) sweep  → compare #clusters and bits: Original vs Modified
  2. λ sweep at fixed γ    → find suitable λ for B_cross penalty
  3. Multi-dataset summary → bits, CC, cross-edges bar chart

Output
------
  section3_fig1_resolution.png
  section3_fig2_lambda_sweep.png
  section3_fig3_multi_dataset.png
"""

import math
import random
from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
DATASETS = [
    "data/fb-pages-food.edges",
    "data/soc-anybeat.edges",
    "data/soc-hamsterster.edges",
]

GAMMA_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]  # CPM resolution sweep
LAMBDA_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]  # B_cross penalty sweep
FIXED_GAMMA = 0.8  # resolution used during λ sweep

# Modified objective weights (α, β fixed; λ swept separately)
ALPHA = 1.0  # weight on H_CPM term
BETA = 1.0  # weight on Σ C̄(C) term
LAMBDA_DEF = 1.5  # default λ used during γ sweep

MAX_ITERS = 6
MAX_LEVELS = 1
SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH LOADING
# ═══════════════════════════════════════════════════════════════════════════════
def load_graph(path):
    G = nx.Graph()
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) < 2:
                    continue
                try:
                    u, v = int(parts[0]), int(parts[1])
                    if u != v:
                        G.add_edge(u, v)
                except ValueError:
                    continue
    except FileNotFoundError:
        return None
    G.remove_edges_from(nx.selfloop_edges(G))
    return G if G.number_of_nodes() > 0 else None


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH-LEVEL PRECOMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════
def precompute(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    nodes = sorted(G.nodes())
    adj = {v: set(G[v]) for v in G.nodes()}
    cc = nx.clustering(G)

    # enumerate triangles (u < v < w)
    triangles = []
    for u in nodes:
        Nu = sorted(w for w in adj[u] if w > u)
        for i, v in enumerate(Nu):
            Nv = {w for w in adj[v] if w > v}
            for w in sorted(set(Nu[i + 1 :]) & Nv):
                triangles.append((u, v, w))

    # edge → triangle count
    etcount = defaultdict(int)
    for u, v, w in triangles:
        for a, b in ((u, v), (u, w), (v, w)):
            etcount[(min(a, b), max(a, b))] += 1

    Eset = {(min(u, v), max(u, v)) for u, v in G.edges()}
    bpi_n = math.ceil(math.log2(max(2, n)))

    return dict(
        G=G, n=n, m=m, adj=adj, cc=cc, triangles=triangles, etcount=etcount, Eset=Eset, bpi_n=bpi_n
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GREEDY TRIANGLE PACKING (edge-disjoint within a node set)
# ═══════════════════════════════════════════════════════════════════════════════
def greedy_triangles(node_set, triangles):
    used, T_sel = set(), 0
    cset = set(node_set)
    for u, v, w in triangles:
        if u not in cset or v not in cset or w not in cset:
            continue
        edges = [(min(u, v), max(u, v)), (min(u, w), max(u, w)), (min(v, w), max(v, w))]
        if any(e in used for e in edges):
            continue
        used.update(edges)
        T_sel += 1
    return T_sel, used


# ═══════════════════════════════════════════════════════════════════════════════
# BIT-COST FOR A PARTITION (hybrid: per-cluster choose cheapest encoding)
# ═══════════════════════════════════════════════════════════════════════════════
def bits_for_partition(clusters, pre):
    G, Eset, bpi_n = pre["G"], pre["Eset"], pre["bpi_n"]
    triangles = pre["triangles"]
    node2c = {v: c for c, cl in enumerate(clusters) for v in cl}
    total = 0
    for cl in clusters:
        cset = set(cl)
        nc = len(cset)
        int_e = [(u, v) for u, v in Eset if u in cset and v in cset]
        mc = len(int_e)
        T, used = greedy_triangles(cset, triangles)
        mr = mc - len(used)
        nr = nc - len({node for e in used for node in e})
        # choose cheaper: adj-list vs hybrid-triplet
        cost_adj = nc + mc
        cost_tri = 3 * T + (nr + mr)
        total += min(cost_adj, cost_tri)
    # inter-cluster edges
    inter = sum(1 for u, v in Eset if node2c.get(u) != node2c.get(v))
    total += inter
    return (total + 2) * bpi_n  # +2 for minimal header


# ═══════════════════════════════════════════════════════════════════════════════
# PARTITION STATISTICS (for delta functions)
# ═══════════════════════════════════════════════════════════════════════════════
def partition_stats(clusters, pre):
    G = pre["G"]
    cc = pre["cc"]
    k = len(clusters)
    ec = [0] * k
    nc = [len(clusters[i]) for i in range(k)]
    sumcc = [sum(cc.get(v, 0.0) for v in clusters[i]) for i in range(k)]
    node2c = {v: c for c, cl in enumerate(clusters) for v in cl}
    for u, v in G.edges():
        cu = node2c.get(u)
        cv = node2c.get(v)
        if cu is not None and cu == cv:
            ec[cu] += 1
    return {"e": ec, "n": nc, "sumcc": sumcc, "node2c": node2c}


# ═══════════════════════════════════════════════════════════════════════════════
# DELTA FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def _neighbour_counts(v, Ci, Cj, clusters, adj):
    Ci_set = set(clusters[Ci])
    Cj_set = set(clusters[Cj])
    kCi = sum(1 for u in adj[v] if u in Ci_set and u != v)
    kCj = sum(1 for u in adj[v] if u in Cj_set)
    return kCi, kCj


def delta_cpm(v, Ci, Cj, clusters, stats, pre, gamma, **_):
    """Original Leiden: J = Σ_C [e_C − γ·n_C(n_C−1)/2]"""
    e, n = stats["e"], stats["n"]
    kCi, kCj = _neighbour_counts(v, Ci, Cj, clusters, pre["adj"])

    def q(ev, nv):
        return ev - gamma * nv * (nv - 1) / 2

    return q(e[Cj] + kCj, n[Cj] + 1) - q(e[Cj], n[Cj]) + q(e[Ci] - kCi, n[Ci] - 1) - q(e[Ci], n[Ci])


def delta_modified(v, Ci, Cj, clusters, stats, pre, gamma, lam=LAMBDA_DEF):
    """
    Modified objective:
      J(P) = α · H_CPM(P)  +  β · Σ C̄(C)  −  λ · B_cross(P)

    ΔJ = α·ΔCPM  +  β·Δ(avg_CC_sum)  −  λ·ΔB_cross
    ΔB_cross  = k_to_Ci − k_to_Cj   (move v: Ci→Cj causes more cross edges to Ci)
    """
    e, n, sumcc = stats["e"], stats["n"], stats["sumcc"]
    cc_v = pre["cc"].get(v, 0.0)
    kCi, kCj = _neighbour_counts(v, Ci, Cj, clusters, pre["adj"])

    # ── α · ΔCPM ──────────────────────────────────────────────────────────
    def q(ev, nv):
        return ev - gamma * nv * (nv - 1) / 2

    d_cpm = (
        q(e[Cj] + kCj, n[Cj] + 1) - q(e[Cj], n[Cj]) + q(e[Ci] - kCi, n[Ci] - 1) - q(e[Ci], n[Ci])
    )

    # ── β · Δ(Σ C̄(C)) ────────────────────────────────────────────────────
    avg_cc = lambda s, nv: (s / nv) if nv > 0 else 0.0
    d_cc = (avg_cc(sumcc[Cj] + cc_v, n[Cj] + 1) - avg_cc(sumcc[Cj], n[Cj])) + (
        avg_cc(sumcc[Ci] - cc_v, n[Ci] - 1) - avg_cc(sumcc[Ci], n[Ci])
    )

    # ── −λ · ΔB_cross ─────────────────────────────────────────────────────
    # Moving v from Ci→Cj: +kCi new cross edges (to Ci), −kCj removed (from Cj)
    d_cross = kCi - kCj  # positive → more cross edges → bad
    # Contribution to J: −λ·ΔB_cross → we want this positive when d_cross < 0
    d_penalty = -lam * d_cross

    return ALPHA * d_cpm + BETA * d_cc + d_penalty


# ═══════════════════════════════════════════════════════════════════════════════
# LEIDEN-STYLE LOCAL MOVING (generic)
# ═══════════════════════════════════════════════════════════════════════════════
def leiden_run(pre, delta_fn, gamma, lam=LAMBDA_DEF):
    G = pre["G"]
    G_local = G.copy()
    partition = [[v] for v in G_local.nodes()]
    level = 0
    improved_global = True
    while improved_global and level < MAX_LEVELS:
        improved_global = False
        for _ in range(MAX_ITERS):
            stats = partition_stats(partition, pre)
            node2c = stats["node2c"]
            moved = False
            nodes = list(G_local.nodes())
            random.shuffle(nodes)
            for v in nodes:
                Ci = node2c.get(v)
                if Ci is None:
                    continue
                neigh_cids = {node2c[u] for u in G_local[v] if u in node2c} | {Ci}
                best_d, best_t = 0.0, Ci
                for Cj in neigh_cids:
                    if Cj == Ci:
                        continue
                    d = delta_fn(v, Ci, Cj, partition, stats, pre, gamma=gamma, lam=lam)
                    if d > best_d:
                        best_d, best_t = d, Cj
                if best_t != Ci and best_d > 1e-12:
                    partition[Ci].remove(v)
                    partition[best_t].append(v)
                    node2c[v] = best_t
                    moved = True
            if not moved:
                break
            else:
                improved_global = True
        # refinement: keep only connected components
        new_part = []
        for c in partition:
            if not c:
                continue
            for comp in nx.connected_components(G_local.subgraph(c)):
                new_part.append(list(comp))
        partition = new_part
        # aggregation
        mapping = {v: cid for cid, c in enumerate(partition) for v in c}
        H = nx.Graph()
        for cid in range(len(partition)):
            H.add_node(cid)
        for u, v in G_local.edges():
            cu, cv = mapping[u], mapping[v]
            if cu == cv:
                continue
            if H.has_edge(cu, cv):
                H[cu][cv]["weight"] += 1
            else:
                H.add_edge(cu, cv, weight=1)
        if H.number_of_nodes() == G_local.number_of_nodes():
            break
        G_local = H
        partition = [[v] for v in G_local.nodes()]
        level += 1
    return [c for c in partition if c]  # drop empty clusters


# ═══════════════════════════════════════════════════════════════════════════════
# NO-CLUSTERING BASELINE  (same three methods as test.py)
# ═══════════════════════════════════════════════════════════════════════════════
def _bpi(x):
    return math.ceil(math.log2(x)) if x > 1 else 1


def bits_no_clustering(pre):
    """
    Treat the entire graph as one cluster; compute best of:
      Method 1: m·log n + n·log m          (adjacency list)
      Method 2: 3T·log n + 2m'·log n'      (triplets + couple)
      Method 3: 3T·log n + m'·log n' + n'·log m'  (hybrid)
    Returns dict with bits and the winning method label.
    """
    n, m = pre["n"], pre["m"]
    triangles = pre["triangles"]
    Eset = pre["Eset"]

    logn = _bpi(n)
    logm = _bpi(m)

    # Method 1
    b1 = m * logn + n * logm

    # greedy triangle packing on whole graph
    T, used = greedy_triangles(set(pre["G"].nodes()), triangles)
    E_rem = Eset - used
    ml = len(E_rem)
    nl = len({node for u, v in E_rem for node in (u, v)})
    lognl = _bpi(nl) if nl > 1 else 1
    logml = _bpi(ml) if ml > 1 else 1

    # Method 2
    b2 = 3 * T * logn + 2 * ml * lognl

    # Method 3
    b3 = 3 * T * logn + ml * lognl + nl * logml

    best = min(b1, b2, b3)
    label = ["Method1(adj)", "Method2(tri+couple)", "Method3(hybrid)"][[b1, b2, b3].index(best)]
    return dict(
        bits=best,
        best_method=label,
        b1=b1,
        b2=b2,
        b3=b3,
        k=1,
        cc=float(np.mean(list(pre["cc"].values()))),
        cross=0,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AUXILIARY METRICS
# ═══════════════════════════════════════════════════════════════════════════════
def avg_intra_cc(clusters, pre):
    """Mean of per-cluster average CC."""
    cc = pre["cc"]
    vals = []
    for cl in clusters:
        if cl:
            vals.append(sum(cc.get(v, 0.0) for v in cl) / len(cl))
    return float(np.mean(vals)) if vals else 0.0


def cross_edges(clusters, pre):
    """Number of inter-cluster edges."""
    node2c = {v: c for c, cl in enumerate(clusters) for v in cl}
    return sum(1 for u, v in pre["Eset"] if node2c.get(u) != node2c.get(v))


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════
def run_gamma_sweep(pre):
    """Sweep γ; compare original CPM vs modified J(P)."""
    base_bits = (pre["n"] + pre["m"]) * pre["bpi_n"]
    rows_orig, rows_mod = [], []
    for gamma in GAMMA_VALUES:
        print(f"    γ={gamma:.1f} ", end="", flush=True)

        p_orig = leiden_run(pre, delta_cpm, gamma, lam=0.0)
        p_mod = leiden_run(pre, delta_modified, gamma, lam=LAMBDA_DEF)
        print(f"clusters: orig={len(p_orig)}  mod={len(p_mod)}")

        rows_orig.append(
            dict(
                gamma=gamma,
                k=len(p_orig),
                bits=bits_for_partition(p_orig, pre),
                cc=avg_intra_cc(p_orig, pre),
                cross=cross_edges(p_orig, pre),
            )
        )
        rows_mod.append(
            dict(
                gamma=gamma,
                k=len(p_mod),
                bits=bits_for_partition(p_mod, pre),
                cc=avg_intra_cc(p_mod, pre),
                cross=cross_edges(p_mod, pre),
            )
        )
    return rows_orig, rows_mod, base_bits


def run_lambda_sweep(pre, gamma=FIXED_GAMMA):
    """Sweep λ at fixed γ to show how to choose λ."""
    rows = []
    for lam in LAMBDA_VALUES:
        p = leiden_run(pre, delta_modified, gamma, lam=lam)
        rows.append(
            dict(
                lam=lam,
                k=len(p),
                bits=bits_for_partition(p, pre),
                cc=avg_intra_cc(p, pre),
                cross=cross_edges(p, pre),
            )
        )
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Resolution sweep: clusters & bits (3×2 grid, one column per metric)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_resolution(all_data, fname="section3_fig1_resolution.png"):
    nd = len(all_data)
    fig, axes = plt.subplots(nd, 3, figsize=(15, 4 * nd), facecolor="white")
    if nd == 1:
        axes = [axes]
    fig.suptitle(
        "Figure 1 — Resolution (γ) Sweep: Original CPM vs Modified J(P)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for row, (name, orig, mod, base_bits) in enumerate(all_data):
        ax = axes[row]
        gammas = [r["gamma"] for r in orig]

        # ── col 0: resolution vs #clusters ─────────────────────────────────
        ax[0].plot(
            gammas,
            [r["k"] for r in orig],
            "o-",
            color="steelblue",
            label="Original CPM",
            linewidth=1.8,
        )
        ax[0].plot(
            gammas,
            [r["k"] for r in mod],
            "s--",
            color="tomato",
            label="Modified J(P)",
            linewidth=1.8,
        )
        ax[0].set_title(f"{name}\nResolution vs #Clusters", fontsize=9, fontweight="bold")
        ax[0].set_xlabel("Resolution (γ)")
        ax[0].set_ylabel("Number of clusters")
        ax[0].legend(fontsize=8)
        ax[0].grid(True, alpha=0.3)

        # ── col 1: resolution vs bits ───────────────────────────────────────
        ax[1].plot(
            gammas,
            [r["bits"] for r in orig],
            "o-",
            color="steelblue",
            label="Original CPM",
            linewidth=1.8,
        )
        ax[1].plot(
            gammas,
            [r["bits"] for r in mod],
            "s--",
            color="tomato",
            label="Modified J(P)",
            linewidth=1.8,
        )
        ax[1].axhline(
            base_bits, color="gray", linestyle=":", linewidth=1.5, label="Baseline adj-list"
        )
        ax[1].set_title(f"{name}\nResolution vs Bits", fontsize=9, fontweight="bold")
        ax[1].set_xlabel("Resolution (γ)")
        ax[1].set_ylabel("Bits needed")
        ax[1].legend(fontsize=8)
        ax[1].grid(True, alpha=0.3)

        # ── col 2: #clusters vs bits (scatter with gamma labels) ────────────
        ax[2].plot(
            [r["k"] for r in orig],
            [r["bits"] for r in orig],
            "o-",
            color="steelblue",
            label="Original CPM",
            linewidth=1.8,
        )
        ax[2].plot(
            [r["k"] for r in mod],
            [r["bits"] for r in mod],
            "s--",
            color="tomato",
            label="Modified J(P)",
            linewidth=1.8,
        )
        ax[2].axhline(
            base_bits, color="gray", linestyle=":", linewidth=1.5, label="Baseline adj-list"
        )
        # annotate gamma values on modified curve
        for r in mod[::2]:
            ax[2].annotate(
                f'γ={r["gamma"]}',
                (r["k"], r["bits"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color="tomato",
            )
        ax[2].set_title(f"{name}\n#Clusters vs Bits", fontsize=9, fontweight="bold")
        ax[2].set_xlabel("#Clusters")
        ax[2].set_ylabel("Bits needed")
        ax[2].legend(fontsize=8)
        ax[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Saved] {fname}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — λ sweep (3 panels: bits, #clusters, CC & cross edges)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_lambda_sweep(all_lam_data, fname="section3_fig2_lambda_sweep.png"):
    nd = len(all_lam_data)
    colors = plt.cm.tab10(np.linspace(0, 0.6, nd))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    fig.suptitle(
        f"Figure 2 — λ Sweep (fixed γ={FIXED_GAMMA}): Choosing the B_cross Penalty Weight",
        fontsize=13,
        fontweight="bold",
    )

    for i, (name, rows) in enumerate(all_lam_data):
        lams = [r["lam"] for r in rows]
        bits = [r["bits"] for r in rows]
        ks = [r["k"] for r in rows]
        ccs = [r["cc"] for r in rows]
        c = colors[i]

        # panel 0: λ vs bits
        axes[0].plot(lams, bits, "o-", color=c, label=name, linewidth=1.8)
        best_idx = int(np.argmin(bits))
        axes[0].axvline(lams[best_idx], color=c, linestyle=":", alpha=0.6)
        axes[0].annotate(
            f"  λ*={lams[best_idx]}", (lams[best_idx], bits[best_idx]), fontsize=7.5, color=c
        )

        # panel 1: λ vs #clusters
        axes[1].plot(lams, ks, "s-", color=c, label=name, linewidth=1.8)

        # panel 2: λ vs avg intra-CC and cross edges (dual axis)
        axes[2].plot(lams, ccs, "o-", color=c, linewidth=1.8)

    axes[0].set_xlabel("λ (B_cross penalty)")
    axes[0].set_ylabel("Bits needed")
    axes[0].set_title("λ vs Bits  (★ = minimum)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("λ (B_cross penalty)")
    axes[1].set_ylabel("Number of clusters")
    axes[1].set_title("λ vs #Clusters", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("λ (B_cross penalty)")
    axes[2].set_ylabel("Avg intra-cluster CC")
    axes[2].set_title("λ vs Avg Intra-Cluster CC", fontweight="bold")
    handles = [
        plt.Line2D([0], [0], color=colors[i], linewidth=1.8, label=n)
        for i, (n, _) in enumerate(all_lam_data)
    ]
    axes[2].legend(handles=handles, fontsize=8)
    axes[2].grid(True, alpha=0.3)

    # annotation explaining λ choice
    fig.text(
        0.5,
        -0.02,
        "Interpretation: λ=0 recovers original CPM. "
        "Increasing λ penalises cross-cluster edges → fewer but denser clusters. "
        "The optimal λ★ minimises total bit cost.",
        ha="center",
        fontsize=9,
        style="italic",
        color="#444444",
    )

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Saved] {fname}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Multi-dataset summary bar chart at fixed γ and λ
# ═══════════════════════════════════════════════════════════════════════════════
def plot_multi_dataset(summary, fname="section3_fig3_multi_dataset.png"):
    """
    summary: list of (name, nocl_row, orig_row, mod_row).
    Three bars per dataset: No Clustering / Original CPM / Modified J(P).
    """
    names = [s[0] for s in summary]
    bits_nocl = [s[1]["bits"] for s in summary]
    bits_orig = [s[2]["bits"] for s in summary]
    bits_mod = [s[3]["bits"] for s in summary]
    cc_nocl = [s[1]["cc"] for s in summary]
    cc_orig = [s[2]["cc"] for s in summary]
    cc_mod = [s[3]["cc"] for s in summary]
    cross_nocl = [s[1]["cross"] for s in summary]
    cross_orig = [s[2]["cross"] for s in summary]
    cross_mod = [s[3]["cross"] for s in summary]
    k_nocl = [s[1]["k"] for s in summary]
    k_orig = [s[2]["k"] for s in summary]
    k_mod = [s[3]["k"] for s in summary]

    x = np.arange(len(names))
    w = 0.25  # narrower bars to fit three per group

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="white")
    fig.suptitle(
        f"Figure 3 — Multi-Dataset Summary  (γ={FIXED_GAMMA}, λ={LAMBDA_DEF})\n"
        "No Clustering  vs  Original CPM  vs  Modified J(P) = α·H_CPM + β·ΣC̄(C) − λ·B_cross",
        fontsize=12,
        fontweight="bold",
    )

    def bar_panel(ax, nocl, orig, mod, ylabel, title):
        ax.bar(x - w, nocl, w, label="No Clustering", color="#888888", alpha=0.85)
        b1s = ax.bar(x, orig, w, label="Original CPM", color="steelblue", alpha=0.85)
        b2s = ax.bar(x + w, mod, w, label="Modified J(P)", color="tomato", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        # % change of Modified vs No-Clustering on the modified bar
        for b_ref, b2 in zip(nocl, b2s):
            pct_val = (b2.get_height() - b_ref) / b_ref * 100 if b_ref else 0
            colour = "green" if pct_val < 0 else "red"
            ax.text(
                b2.get_x() + b2.get_width() / 2,
                b2.get_height() * 1.01,
                f"{pct_val:+.1f}%",
                ha="center",
                fontsize=7,
                color=colour,
                fontweight="bold",
            )
        # % change of Original CPM vs No-Clustering
        for b_ref, b1 in zip(nocl, b1s):
            pct_val = (b1.get_height() - b_ref) / b_ref * 100 if b_ref else 0
            colour = "green" if pct_val < 0 else "red"
            ax.text(
                b1.get_x() + b1.get_width() / 2,
                b1.get_height() * 1.01,
                f"{pct_val:+.1f}%",
                ha="center",
                fontsize=7,
                color=colour,
                fontweight="bold",
            )

    bar_panel(
        axes[0, 0], bits_nocl, bits_orig, bits_mod, "Bits needed", "Encoding Bits  (lower = better)"
    )
    bar_panel(
        axes[0, 1],
        cc_nocl,
        cc_orig,
        cc_mod,
        "Avg intra-cluster CC",
        "Average Intra-Cluster Clustering Coeff  (higher = better)",
    )
    bar_panel(
        axes[1, 0],
        cross_nocl,
        cross_orig,
        cross_mod,
        "Cross-cluster edges",
        "Inter-Cluster Edges  (lower = better)",
    )
    bar_panel(axes[1, 1], k_nocl, k_orig, k_mod, "Number of clusters", "Number of Clusters")

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Saved] {fname}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  Section 3 — Modified Clustering Objective for Graph Compression")
print("  J(P) = α·H_CPM(P) + β·Σ C̄(C) − λ·B_cross(P)")
print(f"  α={ALPHA}  β={BETA}  λ_default={LAMBDA_DEF}  γ_sweep={GAMMA_VALUES}")
print("=" * 70)

all_gamma_data = []  # for Figure 1
all_lam_data = []  # for Figure 2
summary = []  # for Figure 3

for ds_path in DATASETS:
    name = ds_path.replace("data/", "").replace(".edges", "")
    print(f"\n── Dataset: {name} ──")
    G = load_graph(ds_path)
    if G is None:
        print(f"  [SKIP] {ds_path} not found or empty.")
        continue

    pre = precompute(G)
    print(f'  n={pre["n"]}  m={pre["m"]}  triangles={len(pre["triangles"])}')

    # ── 1. γ sweep ────────────────────────────────────────────────────────
    print("  Running γ sweep...")
    orig_rows, mod_rows, base_bits = run_gamma_sweep(pre)
    all_gamma_data.append((name, orig_rows, mod_rows, base_bits))

    # ── 2. λ sweep at fixed γ ─────────────────────────────────────────────
    print(f"  Running λ sweep (γ={FIXED_GAMMA})...")
    lam_rows = run_lambda_sweep(pre, gamma=FIXED_GAMMA)
    all_lam_data.append((name, lam_rows))

    # ── 3. Summary row at fixed γ, best λ from sweep ──────────────────────
    best_lam_idx = int(np.argmin([r["bits"] for r in lam_rows]))
    best_lam = lam_rows[best_lam_idx]["lam"]
    print(f"  Best λ for {name}: {best_lam}")

    # re-run at FIXED_GAMMA with lam=0 (original) and lam=best_lam (modified)
    p_orig = leiden_run(pre, delta_cpm, FIXED_GAMMA, lam=0.0)
    p_mod = leiden_run(pre, delta_modified, FIXED_GAMMA, lam=LAMBDA_DEF)
    nocl = bits_no_clustering(pre)
    print(f'  No-clustering baseline: {nocl["best_method"]}  bits={nocl["bits"]:,}')
    summary.append(
        (
            name,
            nocl,
            dict(
                k=len(p_orig),
                bits=bits_for_partition(p_orig, pre),
                cc=avg_intra_cc(p_orig, pre),
                cross=cross_edges(p_orig, pre),
            ),
            dict(
                k=len(p_mod),
                bits=bits_for_partition(p_mod, pre),
                cc=avg_intra_cc(p_mod, pre),
                cross=cross_edges(p_mod, pre),
            ),
        )
    )

    # ── console summary ───────────────────────────────────────────────────
    print(
        f'\n  {"γ":>5}  {"#k_orig":>8}  {"bits_orig":>11}  '
        f'{"#k_mod":>7}  {"bits_mod":>10}  {"Δbits%":>8}'
    )
    print("  " + "-" * 60)
    for o, m_ in zip(orig_rows, mod_rows):
        pct = (m_["bits"] - o["bits"]) / o["bits"] * 100
        mark = " ◄" if pct < 0 else ""
        print(
            f'  {o["gamma"]:>5.1f}  {o["k"]:>8}  {o["bits"]:>11,}  '
            f'{m_["k"]:>7}  {m_["bits"]:>10,}  {pct:>+7.1f}%{mark}'
        )

# ── generate figures ───────────────────────────────────────────────────────────
if all_gamma_data:
    plot_resolution(all_gamma_data)
if all_lam_data:
    plot_lambda_sweep(all_lam_data)
if summary:
    plot_multi_dataset(summary)

print("\nDone. Three figures saved:")
print("  section3_fig1_resolution.png   — γ sweep: clusters & bits")
print("  section3_fig2_lambda_sweep.png — λ sweep: choosing optimal λ")
print("  section3_fig3_multi_dataset.png — dataset comparison bar chart")
