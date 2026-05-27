"""
Parses the linear-weight and squared-weight SEAM run logs and produces a
comprehensive 4-panel summary PNG:
  Panel A — AUC-ROC bar chart: all 4 methods × all 15 (dataset, motif) pairs
  Panel B — Accuracy bar chart (same layout)
  Panel C — F1-score bar chart
  Panel D — Summary table: mean ± std across all pairs for each method
"""
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

LOG_LINEAR = "/tmp/seam_weighted3.log"
LOG_SQUARED = "/tmp/seam_sq_weight.log"
OUT_PNG = "results/weight_comparison_summary.png"

# ── Parse one log file ────────────────────────────────────────────────────────
BLOCK_RE = re.compile(r"Experiment 2:.*?\[(.+?)_(.+?)\]")
ORIG_RE = re.compile(
    r"Original SEAM\s+\[1 ordering\]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)
MOD_RE = re.compile(
    r"Modified SEAM\s+\[avg k! orderings\]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)
WTD_RE = re.compile(
    r"Weighted SEAM\s+\[.*?weighted avg\]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)


def parse_log(path):
    """Returns list of dicts: {dataset, motif, orig, mod, wtd} where each
    is a dict {auc, acc, f1}."""
    records = []
    with open(path) as f:
        text = f.read()

    # Split on Experiment 2 headers
    parts = re.split(r"={3,}\s*\n\s*Experiment 2:", text)
    for part in parts[1:]:
        header = re.search(r"\[(.+?)_(.+?)\]", part)
        if not header:
            continue
        dataset = header.group(1)
        motif = header.group(2)

        m_o = ORIG_RE.search(part)
        m_m = MOD_RE.search(part)
        m_w = WTD_RE.search(part)

        def _extract(m):
            if not m:
                return {"auc": np.nan, "acc": np.nan, "f1": np.nan}
            return {"auc": float(m.group(1)), "acc": float(m.group(2)), "f1": float(m.group(5))}

        records.append(
            dict(
                dataset=dataset,
                motif=motif,
                orig=_extract(m_o),
                mod=_extract(m_m),
                wtd=_extract(m_w),
            )
        )
    return records


linear_recs = parse_log(LOG_LINEAR)
squared_recs = parse_log(LOG_SQUARED)
print(f"Parsed {len(linear_recs)} linear records, {len(squared_recs)} squared records")

# Build lookup by (dataset, motif)
lin_map = {(r["dataset"], r["motif"]): r for r in linear_recs}
sq_map = {(r["dataset"], r["motif"]): r for r in squared_recs}

keys = sorted(set(lin_map) & set(sq_map))  # pairs present in both
print(f"Common pairs: {len(keys)}")

# ── Build arrays: shape (n_pairs, 4_methods) ─────────────────────────────────
METHODS = ["Original", "Modified", "Linear\nWeighted", "Squared\nWeighted"]
COLORS = ["#2166ac", "#d6604d", "#33a02c", "#9467bd"]


def build_matrix(metric):
    mat = np.full((len(keys), 4), np.nan)
    for i, k in enumerate(keys):
        lr = lin_map[k]
        sr = sq_map[k]
        mat[i, 0] = lr["orig"][metric]
        mat[i, 1] = lr["mod"][metric]
        mat[i, 2] = lr["wtd"][metric]
        mat[i, 3] = sr["wtd"][metric]
    return mat


auc_mat = build_matrix("auc")
acc_mat = build_matrix("acc")
f1_mat = build_matrix("f1")

xlabels = [
    f"{ds.replace('soc-themarker','themarker').replace('web-BerkStan-dir','BerkStan').replace('SFHH-conf-sensor','SFHH')}\n{m}"
    for ds, m in keys
]

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 20), facecolor="white")
gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.35, height_ratios=[1, 1, 1.1])

ax_auc = fig.add_subplot(gs[0, :])
ax_acc = fig.add_subplot(gs[1, 0])
ax_f1 = fig.add_subplot(gs[1, 1])
ax_tbl = fig.add_subplot(gs[2, :])


def bar_panel(ax, mat, title, ylabel, ylim=(0, 1.05)):
    n = len(keys)
    bw = 0.18
    x = np.arange(n)
    for j, (mname, col) in enumerate(zip(METHODS, COLORS)):
        offset = (j - 1.5) * bw
        vals = mat[:, j]
        bars = ax.bar(
            x + offset,
            np.where(np.isnan(vals), 0, vals),
            bw,
            label=mname,
            color=col,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.5, rotation=35, ha="right")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    ax.set_ylim(*ylim)
    ax.legend(fontsize=8.5, loc="lower right", ncol=4)
    ax.grid(axis="y", alpha=0.3, ls="--")
    ax.set_facecolor("#fafafa")


bar_panel(ax_auc, auc_mat, "AUC-ROC — All Methods × All (Dataset, Motif) Pairs", "AUC-ROC")
bar_panel(ax_acc, acc_mat, "Accuracy", "Accuracy")
bar_panel(ax_f1, f1_mat, "F1-Score", "F1-Score")

# ── Summary table panel ────────────────────────────────────────────────────────
ax_tbl.axis("off")

row_labels = [
    "Original SEAM",
    "Modified SEAM",
    "Weighted SEAM (linear  |P−0.5|+ε)",
    "Weighted SEAM (squared |P−0.5|²+ε)",
]


def _ms(arr):
    v = arr[~np.isnan(arr)]
    if len(v) == 0:
        return "—"
    return f"{v.mean()*100:.2f} ± {v.std()*100:.2f}"


col_labels = ["Method", "Mean AUC (%)", "Mean Acc (%)", "Mean F1 (%)"]
tbl_data = []
for j, name in enumerate(row_labels):
    tbl_data.append([name, _ms(auc_mat[:, j]), _ms(acc_mat[:, j]), _ms(f1_mat[:, j])])

tbl = ax_tbl.table(
    cellText=tbl_data,
    colLabels=col_labels,
    cellLoc="center",
    loc="center",
    bbox=[0, 0.05, 1, 0.9],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)

# Header styling
for ci in range(len(col_labels)):
    tbl[0, ci].set_facecolor("#1A3A5C")
    tbl[0, ci].set_text_props(color="white", fontweight="bold")
    tbl[0, ci].set_height(0.16)

# Row styling
row_colors = ["#FDFDFD", "#FDE8E4", "#E4F5E4", "#EDE4F5"]
for ri in range(1, 5):
    for ci in range(len(col_labels)):
        tbl[ri, ci].set_facecolor(row_colors[ri - 1])
        tbl[ri, ci].set_height(0.15)
        if ci == 0:
            tbl[ri, ci].set_text_props(fontweight="bold", color=COLORS[ri - 1])

tbl.auto_set_column_width([0, 1, 2, 3])
ax_tbl.set_title(
    "Summary Table — Mean ± Std across 15 (dataset, motif) pairs × 3 seeds\n"
    "Linear weight: w = |P−0.5| + ε  |  Squared weight: w = |P−0.5|² + ε",
    fontsize=11,
    fontweight="bold",
    pad=10,
)

fig.suptitle(
    "SEAM Weighting Strategy Comparison\n"
    "Original  vs  Modified (avg k!)  vs  Weighted-Linear  vs  Weighted-Squared",
    fontsize=13,
    fontweight="bold",
    y=0.99,
)

plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved → {OUT_PNG}")
