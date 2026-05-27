import math
import os
import matplotlib.pyplot as plt


# ─── helpers ──────────────────────────────────────────────────────────────────
def bpi(x):
    """ceil(log2(x)), minimum 1 — bits needed to address x distinct values."""
    return math.ceil(math.log2(x)) if x > 1 else 1


def _ekey(a, b):
    return (a, b) if a < b else (b, a)


# ─── per-graph pipeline ───────────────────────────────────────────────────────
def analyze_graph(path):
    """
    Full triangle-compression pipeline for one .edges file.
    Returns a result dict, or None if the file is missing / has no triangles.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    if not os.path.exists(path):
        print(f"  [SKIP] {name} — file not found")
        return None

    # 1. read edges
    edges = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if u != v:
                edges.append((u, v))
    if not edges:
        print(f"  [SKIP] {name} — no valid edges")
        return None

    # 2. build graph
    n = max(max(u, v) for u, v in edges)
    adj = [set() for _ in range(n + 1)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    for i in range(1, n + 1):
        adj[i] = sorted(adj[i])
    Elist = [(u, v) for u in range(1, n + 1) for v in adj[u] if v > u]
    m = len(Elist)
    edge_map = {_ekey(u, v): idx for idx, (u, v) in enumerate(Elist, start=1)}

    # 3. enumerate triangles (u < v < w)
    triangles = []
    for u in range(1, n + 1):
        Nu = [x for x in adj[u] if x > u]
        for i, v in enumerate(Nu):
            Nv = {x for x in adj[v] if x > v}
            for w in sorted(set(Nu[i + 1 :]) & Nv):
                triangles.append((u, v, w))
    T_all = len(triangles)
    if T_all == 0:
        print(f"  [SKIP] {name} — no triangles found")
        return None

    # 4. edge-triangle counts + score
    edge_tri_count = [0] * (m + 1)
    tri_eids = []
    for u, v, w in triangles:
        e1, e2, e3 = (edge_map[_ekey(u, v)], edge_map[_ekey(u, w)], edge_map[_ekey(v, w)])
        tri_eids.append((e1, e2, e3))
        edge_tri_count[e1] += 1
        edge_tri_count[e2] += 1
        edge_tri_count[e3] += 1

    order = sorted(range(T_all), key=lambda i: sum(edge_tri_count[e] for e in tri_eids[i]))

    # 5. greedy edge-disjoint triangle selection
    used = [False] * (m + 1)
    selected = []
    for i in order:
        e1, e2, e3 = tri_eids[i]
        if not (used[e1] or used[e2] or used[e3]):
            selected.append(triangles[i])
            used[e1] = used[e2] = used[e3] = True
    T = len(selected)

    # 6. remaining graph after triangle removal
    covered = set()
    for u, v, w in selected:
        covered |= {_ekey(u, v), _ekey(u, w), _ekey(v, w)}
    E_rem = [e for e in Elist if e not in covered]
    ml = len(E_rem)

    # 7. bit-cost for each method
    logn = bpi(n)

    # Method 1 — Adjacency list:  2m·log n
    bits_adj = 2 * m * logn
    # Method 2 — Triplets + remaining edges:  3T·log n + m'·log n
    bits_couple = 3 * T * logn + ml * logn

    print(
        f"  {name:<32}  n={n:>7,}  m={m:>8,}  T={T_all:>7,}  "
        f"adj={bits_adj:>10,}  couple={bits_couple:>10,}"
    )

    return dict(name=name, n=n, m=m, T_all=T_all, T=T, bits_adj=bits_adj, bits_couple=bits_couple)


# ─── multi-dataset comparison figure (academic table style) ───────────────────
def save_comparison_figure(results, out="multi_dataset_encoding_comparison.png"):
    """
    Clean academic-style comparison table (like a LaTeX paper table).
    Only colour used: light green highlight for the lowest-bits method per row.
    """
    if not results:
        print("[Figure] No results to plot.")
        return

    C_HIGHLIGHT = "#D6EFD8"  # pale green — lowest bits per dataset row
    C_WHITE = "white"
    C_BLACK = "black"

    ncols = 7
    nrows = len(results)

    # ── cell text ─────────────────────────────────────────────────────────
    cell_text = []
    for r in results:
        cell_text.append(
            [
                r["name"],
                f"{r['n']:,}",
                f"{r['m']:,}",
                f"{r['T_all']:,}",
                f"{r['T']:,}",
                f"{r['bits_adj']:,}",
                f"{r['bits_couple']:,}",
            ]
        )

    # ── cell colours: white everywhere; green only on row-minimum bits cell ─
    BITS_KEYS = ["bits_adj", "bits_couple"]
    BITS_COLS = [5, 6]

    cell_colors = []
    for r in results:
        row_bits = [r[k] for k in BITS_KEYS]
        row_min = min(row_bits)
        row_c = [C_WHITE] * ncols
        for j, key in zip(BITS_COLS, BITS_KEYS):
            if r[key] == row_min:
                row_c[j] = C_HIGHLIGHT
        cell_colors.append(row_c)

    # ── figure ────────────────────────────────────────────────────────────
    row_h_in = 0.38  # inches per data row
    header_h = 1.1  # inches for the two header rows + title space
    fig_h = header_h + nrows * row_h_in + 1.0  # +1 for caption
    fig_w = 17.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.axis("off")

    # ── column headers (two-line: name + formula) ─────────────────────────
    col_labels = [
        "Dataset",
        "Nodes\n(n)",
        "Edges\n(m)",
        "Total\nTriangles",
        "Selected\nTriangles",
        "Method 1  (bits)\nEdge List: 2m·log n",
        "Method 2  (bits)\n3T·log n + m'·log n",
    ]
    col_colors = [C_WHITE] * ncols

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellColours=cell_colors,
        colColours=col_colors,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.1)

    # ── style every cell ──────────────────────────────────────────────────
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor(C_BLACK)
        cell.set_linewidth(0.6)
        if row == 0:
            # header: bold, slightly larger, white bg
            cell.set_facecolor(C_WHITE)
            cell.set_text_props(fontweight="bold", fontsize=9, color=C_BLACK, va="center")
            # thicker top and bottom border for the header row
            cell.set_linewidth(1.0)
        else:
            cell.set_text_props(fontsize=9, va="center")

    # thick outer border: draw a rectangle over the table bounding box
    tbl.auto_set_column_width(list(range(ncols)))

    # bold the highlighted (best-per-row) cells
    for i, r in enumerate(results):
        row_bits = [r[k] for k in BITS_KEYS]
        row_min = min(row_bits)
        for j, key in zip(BITS_COLS, BITS_KEYS):
            if r[key] == row_min:
                tbl[i + 1, j].set_text_props(fontweight="bold", fontsize=9)

    # ── title and caption ─────────────────────────────────────────────────
    fig.text(
        0.5,
        0.98,
        "Table. Encoding Cost Comparison across Graph Datasets",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=C_BLACK,
    )

    caption = (
        "Method 1: Edge list — 2m·log n  |  "
        "Method 2: Triplets + remaining edges — 3T·log n + m'·log n  "
        "(m' = edges remaining after triangle removal)\n"
        "Shaded cell (pale green) = lowest bit cost for that dataset."
    )
    fig.text(
        0.5, 0.01, caption, ha="center", va="bottom", fontsize=8, color="#444444", style="italic"
    )

    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"\n[Figure saved] → {out}")
    plt.close(fig)


# ─── dataset list (edit as needed) ────────────────────────────────────────────
EDGE_FILES = [
    "data/test.edges",
    "data/aves-hens-pecking-order.edges",
    "data/aves-songbird-social.edges",
    "data/aves-weaver-social-11.edges",
    "data/copresence-InVS13.edges",
    "data/fb-pages-artist.edges",
    "data/fb-pages-food.edges",
    "data/fb-pages-media.edges",
    "data/fb-pages-politician.edges",
    "data/ia-dnc-corecipient.edges",
    "data/soc-advogato.edges",
    "data/soc-anybeat.edges",
    "data/soc-hamsterster.edges",
    "data/soc-themarker.edges",
]

# ─── run ──────────────────────────────────────────────────────────────────────
sep = "─" * 105
print(sep)
print("  Graph Compression — Multi-Dataset Analysis")
print(sep)
print(
    f'  {"Dataset":<32}  {"n":>7}  {"m":>8}  {"T_all":>7}  '
    f'{"Method 1 (bits)":>15}  {"Method 2 (bits)":>15}'
)
print(sep)

results = []
for ef in EDGE_FILES:
    r = analyze_graph(ef)
    if r:
        results.append(r)

print(sep)
print(f"  Processed {len(results)} / {len(EDGE_FILES)} datasets.")

if not results:
    raise SystemExit("No datasets could be processed.")

# ─── console summary ──────────────────────────────────────────────────────────
m2_header = "Method 2 (3T·log n+m'·log n)"
print(f'\n  {"Dataset":<32}  {"Method 1 (2m·log n)":>19}  ' f'{m2_header:>28}  {"Best":>8}')
print("  " + "─" * 94)
for r in results:
    b1, b2 = r["bits_adj"], r["bits_couple"]
    best = min(b1, b2)
    tag = {b1: "Method 1", b2: "Method 2"}[best]
    print(f'  {r["name"]:<32}  {b1:>19,}  {b2:>28,}  {tag:>8}')

# ─── figure ───────────────────────────────────────────────────────────────────
save_comparison_figure(results)


def save_compression_ratio_plot(results, out="compression_ratio_vs_edges.png"):
    """
    Two-panel figure showing triplet-encoding suitability as m grows:
      Left:  triangle edge coverage (3T/m) vs m — fraction of edges captured by
             selected triangles; higher = more suitable for triplet encoding.
      Right: absolute bits saved (Method 1 - Method 2) vs m — raw benefit grows
             with graph size.
    Both use log-scale x-axis. A linear trend line is overlaid on the left panel.
    """
    if not results:
        return

    import numpy as np

    data = sorted(results, key=lambda r: r["m"])
    ms = [r["m"] for r in data]
    coverage = [3 * r["T"] / r["m"] for r in data]  # 3T/m
    saved = [r["bits_adj"] - r["bits_couple"] for r in data]  # bits saved
    names = [r["name"] for r in data]

    log_ms = np.log10(ms)

    C1 = "#4C72B0"
    C2 = "#DD8452"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor="white")
    fig.suptitle(
        "Triplet-Encoding Suitability as Number of Edges Grows", fontsize=14, fontweight="bold"
    )

    # ── Left: triangle coverage vs m ────────────────────────────────────────
    ax1.scatter(ms, coverage, color=C1, s=80, zorder=3)
    for x, y, label in zip(ms, coverage, names):
        ax1.annotate(
            label, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#333333"
        )

    # trend line in log space
    coeffs = np.polyfit(log_ms, coverage, 1)
    x_line = np.logspace(log_ms.min() - 0.1, log_ms.max() + 0.1, 200)
    y_line = np.polyval(coeffs, np.log10(x_line))
    ax1.plot(
        x_line,
        y_line,
        color=C1,
        linewidth=1.5,
        linestyle="--",
        alpha=0.7,
        label=f"trend  (slope {coeffs[0]:+.3f} per decade)",
    )

    ax1.set_xscale("log")
    ax1.set_xlabel("Number of edges  m  (log scale)", fontsize=11)
    ax1.set_ylabel("Triangle edge coverage  3T / m", fontsize=11)
    ax1.set_title(
        "Triangle Coverage vs m\n(higher = more suitable for triplet encoding)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylim(0, min(1.05, max(coverage) * 1.3))
    ax1.legend(fontsize=9)
    ax1.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax1.set_axisbelow(True)

    # ── Right: absolute bits saved vs m ─────────────────────────────────────
    ax2.scatter(ms, saved, color=C2, s=80, zorder=3)
    for x, y, label in zip(ms, saved, names):
        ax2.annotate(
            label, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#333333"
        )

    coeffs2 = np.polyfit(log_ms, np.log10(saved), 1)
    y_line2 = 10 ** np.polyval(coeffs2, np.log10(x_line))
    ax2.plot(x_line, y_line2, color=C2, linewidth=1.5, linestyle="--", alpha=0.7, label="trend")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of edges  m  (log scale)", fontsize=11)
    ax2.set_ylabel("Bits saved  (Method 1 − Method 2)  [log scale]", fontsize=11)
    ax2.set_title(
        "Absolute Bits Saved vs m\n(larger graphs → larger absolute gain)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.legend(fontsize=9)
    ax2.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"[Figure saved] → {out}")
    plt.close(fig)


save_compression_ratio_plot(results)
