"""Superseded earlier MINE-1 figure iteration (final v2), kept for provenance."""
#region:#?   4 

"""
KDD-Ready Figures for TRACE KG Paper — MINE-1 Evaluation (Final v2)
=====================================================================

5 publication-quality figures:

  Fig 1: Radar — multi-dimensional quality profile
  Fig 2: Composite metrics (EGU, RWA, SCI) with full names
  Fig 3: Summary dashboard (4 panels, fixed leakage visibility)
  Fig 4: Heatmap — per-metric rank matrix with stars
  Fig 5: Accuracy decomposition — stacked bar showing WHERE accuracy comes from

Color palette: Okabe-Ito colorblind-safe.
All data from compression_analysis_v5.json.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from pathlib import Path
from typing import Dict, List

# ============================================================
# CONFIG
# ============================================================

REPO_ROOT = Path(".").resolve()
V5_JSON = REPO_ROOT / "Experiments/MYNE/Ex1/RES/compression_analysis_v5.json"
FIG_OUT = REPO_ROOT / "Experiments/MYNE/Ex1/RES/figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = ["tracekg", "autoschemakg", "graphrag", "openie", "kggen"]
METHOD_LABELS = {
    "tracekg": "TRACE KG",
    "autoschemakg": "AutoSchemaKG",
    "graphrag": "GraphRAG",
    "openie": "OpenIE",
    "kggen": "KGGen",
}

METHOD_COLORS = {
    "tracekg":      "#0072B2",
    "autoschemakg": "#E69F00",
    "graphrag":     "#882255",
    "openie":       "#44AA99",
    "kggen":        "#999999",
}

DPI = 300
FONT_SIZE = 11

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "font.family": "sans-serif",
    "axes.titlesize": FONT_SIZE + 1,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE - 1,
    "legend.fontsize": FONT_SIZE - 1,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ============================================================
# LOAD DATA
# ============================================================

with open(V5_JSON) as f:
    v5 = json.load(f)

agg = v5["aggregate"]


# ============================================================
# FIG 1: RADAR
# ============================================================

def fig1_radar():
    radar_metrics = [
        ("Ret. Accuracy", "ret_acc",  True),
        ("EGU",           "egu",      True),
        ("RWA",           "rwa",      True),
        ("SCI",           "sci",      True),
        ("Connectivity",  "conn",     True),
        ("Clustering",    "clust",    True),
        ("Low Leakage",   "v4g",      False),
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    N = len(radar_metrics)

    raw = {}
    for m in methods:
        raw[m] = [agg[m][key] for _, key, _ in radar_metrics]

    raw_arr = np.array([raw[m] for m in methods])
    norm = np.zeros_like(raw_arr)
    for j, (_, _, higher) in enumerate(radar_metrics):
        col = raw_arr[:, j]
        mn, mx = col.min(), col.max()
        if mx - mn < 1e-9:
            norm[:, j] = 1.0
        else:
            norm[:, j] = (col - mn) / (mx - mn) if higher else (mx - col) / (mx - mn)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor("#FAFAFA")

    for i, m in enumerate(methods):
        vals = norm[i].tolist() + [norm[i][0]]
        lw = 2.8 if m == "tracekg" else 1.3
        ls = "-" if m == "tracekg" else "--"
        alpha_fill = 0.12 if m == "tracekg" else 0.0
        zorder = 10 if m == "tracekg" else 5
        ax.plot(angles, vals, color=METHOD_COLORS[m], linewidth=lw, linestyle=ls,
                label=METHOD_LABELS[m], zorder=zorder)
        if alpha_fill > 0:
            ax.fill(angles, vals, color=METHOD_COLORS[m], alpha=alpha_fill, zorder=4)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([lbl for lbl, _, _ in radar_metrics], fontsize=FONT_SIZE)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=FONT_SIZE - 2, color="grey")
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.15), frameon=True,
              fancybox=True, shadow=False, edgecolor="#CCCCCC")

    path = FIG_OUT / "fig1_radar_quality_profile.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 2: COMPOSITE BARS
# ============================================================

def fig2_composite_bars():
    metrics = [
        ("EGU (%)",  "egu",  100, "Effective Graph\nUtilization"),
        ("RWA (%)",  "rwa",  100, "Reachability-Weighted\nAccuracy"),
        ("SCI",      "sci",  1,   "Structural Coherence\nIndex"),
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    n_methods = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    colors = [METHOD_COLORS[m] for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))

    for ax_idx, (short_label, key, mult, full_name) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [agg[m][key] * mult for m in methods]
        stds = [agg[m].get(f"{key}_std", 0) * mult for m in methods]

        bars = ax.bar(range(n_methods), vals, color=colors, edgecolor="black",
                      linewidth=0.5, yerr=stds, capsize=4,
                      error_kw={"linewidth": 1, "color": "#555555"})

        trace_idx = methods.index("tracekg")
        bars[trace_idx].set_edgecolor(METHOD_COLORS["tracekg"])
        bars[trace_idx].set_linewidth(2.5)

        for i, (v, s) in enumerate(zip(vals, stds)):
            fw = "bold" if methods[i] == "tracekg" else "normal"
            if mult == 100:
                ax.text(i, v + s + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=FONT_SIZE - 2, fontweight=fw)
            else:
                ax.text(i, v + s + 0.005, f"{v:.4f}", ha="center", va="bottom",
                        fontsize=FONT_SIZE - 2, fontweight=fw)

        ax.set_xticks(range(n_methods))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=FONT_SIZE - 1)
        ax.set_title(short_label, fontweight="bold", fontsize=FONT_SIZE + 1)
        ax.text(0.5, -0.32, full_name, transform=ax.transAxes,
                ha="center", va="top", fontsize=FONT_SIZE - 2,
                fontstyle="italic", color="#555555")
        ax.grid(axis="y", alpha=0.15, linewidth=0.5)
        ax.set_xlim(-0.6, n_methods - 0.4)
        ax.set_axisbelow(True)

    fig.suptitle("Composite Quality Metrics — Higher is Better",
                 fontweight="bold", fontsize=FONT_SIZE + 2)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    path = FIG_OUT / "fig2_composite_metrics.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 3: SUMMARY DASHBOARD (fixed leakage visibility)
# ============================================================

def fig3_summary_dashboard():
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    colors = [METHOD_COLORS[m] for m in methods]
    x = np.arange(n)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax in axes.flat:
        ax.set_axisbelow(True)

    # ── (a) Accuracy + Leakage — SIDE BY SIDE GROUPED BAR ──
    ax = axes[0, 0]
    acc = [agg[m]["ret_acc"] * 100 for m in methods]
    leak = [agg[m]["v4g"] * 100 for m in methods]

    w = 0.38
    bars_acc = ax.bar(x - w/2, acc, w, color=colors, edgecolor="black",
                      linewidth=0.5, label="Retrieval Accuracy (%)")
    bars_leak = ax.bar(x + w/2, leak, w, color="#CC3311", edgecolor="#990000",
                       linewidth=0.5, alpha=0.75, label="Verbatim Leakage (%)")

    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i - w/2, acc[i] + 1.2, f"{acc[i]:.1f}", ha="center", va="bottom",
                fontsize=FONT_SIZE - 2, fontweight=fw)
        # Always show leakage value, even if small
        leak_y = max(leak[i], 1.5)  # minimum height for label visibility
        ax.text(i + w/2, leak_y + 0.8, f"{leak[i]:.1f}", ha="center", va="bottom",
                fontsize=FONT_SIZE - 2, fontweight="bold", color="#990000")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Retrieval Accuracy vs. Verbatim Leakage", fontweight="bold")
    ax.legend(fontsize=FONT_SIZE - 2, loc="upper right", framealpha=0.9)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    # ── (b) TriCR deviation ──
    ax = axes[0, 1]
    tricr = [agg[m]["tri_cr"] for m in methods]
    tricr_dev = [abs(t - 1.0) for t in tricr]

    bars = ax.barh(x, tricr_dev, color=colors, edgecolor="black", linewidth=0.5, height=0.55)

    for i in range(n):
        direction = "▸ expansion" if tricr[i] > 1 else "◂ oversimplified"
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(tricr_dev[i] + 0.04, i, f"{tricr[i]:.2f}  ({direction})",
                va="center", fontsize=FONT_SIZE - 2, fontweight=fw)

    ax.set_yticks(x)
    ax.set_yticklabels(labels)
    ax.set_xlabel("|TriCR − 1.0|  →  lower = better compression")
    ax.set_title("(b) Triple Compression Ratio (ideal = 1.0)", fontweight="bold")
    ax.set_xlim(0, 3.5)
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    # ── (c) EGU ──
    ax = axes[1, 0]
    egu = [agg[m]["egu"] * 100 for m in methods]
    egu_std = [agg[m].get("egu_std", 0) * 100 for m in methods]

    bars = ax.bar(x, egu, color=colors, edgecolor="black", linewidth=0.5,
                  yerr=egu_std, capsize=4, error_kw={"linewidth": 1, "color": "#555555"})

    trace_idx = methods.index("tracekg")
    bars[trace_idx].set_edgecolor(METHOD_COLORS["tracekg"])
    bars[trace_idx].set_linewidth(2.5)

    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, egu[i] + egu_std[i] + 1.5, f"{egu[i]:.1f}%", ha="center",
                va="bottom", fontsize=FONT_SIZE - 1, fontweight=fw)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("EGU (%)")
    ax.set_title("(c) Effective Graph Utilization (EGU)", fontweight="bold")
    ax.text(0.5, -0.28, "EGU = Accuracy × Connectivity × (1 − Leakage)",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 2, fontstyle="italic", color="#555555")
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    # ── (d) Average Rank ──
    ax = axes[1, 1]
    ranks = v5.get("avg_ranks", {})
    sorted_m = sorted([m for m in methods if m in ranks], key=lambda m: ranks[m])
    rank_vals = [ranks[m] for m in sorted_m]
    rank_labels = [METHOD_LABELS[m] for m in sorted_m]
    rank_colors = [METHOD_COLORS[m] for m in sorted_m]

    bars = ax.barh(np.arange(len(sorted_m)), rank_vals, color=rank_colors,
                   edgecolor="black", linewidth=0.5, height=0.55)

    for i, (m, rv) in enumerate(zip(sorted_m, rank_vals)):
        fw = "bold" if m == "tracekg" else "normal"
        ax.text(rv + 0.06, i, f"{rv:.2f}", va="center", fontsize=FONT_SIZE, fontweight=fw)

    ax.text(rank_vals[0] + 0.35, 0, "★", fontsize=16, va="center", ha="center",
            color="#DAA520", fontweight="bold")

    ax.set_yticks(np.arange(len(sorted_m)))
    ax.set_yticklabels(rank_labels, fontsize=FONT_SIZE)
    ax.set_xlabel("Average Rank Across 9 Metrics (lower = better)")
    ax.set_title("(d) Overall Quality Ranking", fontweight="bold")
    ax.set_xlim(0, 5.0)
    ax.axvline(x=1, color="#0072B2", linestyle=":", alpha=0.3, linewidth=1)
    ax.text(1.05, len(sorted_m) - 0.2, "perfect", fontsize=FONT_SIZE - 2,
            color="#0072B2", fontstyle="italic", alpha=0.6)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    plt.tight_layout(h_pad=3.0, w_pad=2.5)

    path = FIG_OUT / "fig3_summary_dashboard.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 4: HEATMAP — Per-metric rank matrix
# ============================================================

def fig4_rank_heatmap():
    """
    Heatmap: rows = methods (sorted by avg rank), cols = metrics.
    Cell color = rank (green=1, red=5). Stars on rank-1 cells.
    One glance: TRACE KG row is mostly green.
    """
    RANK_METRICS = [
        ("Ret.Acc",  "ret_acc",  True),
        ("EGU",      "egu",      True),
        ("RWA",      "rwa",      True),
        ("SCI",      "sci",      True),
        ("Conn.",    "conn",     True),
        ("Clust.",   "clust",    True),
        ("AvgDeg",   "avg_deg",  True),
        ("Leak%",    "v4g",      False),
        ("TriCR→1",  "tri_cr",   None),
    ]

    methods = [m for m in METHOD_ORDER if m in agg]

    # Compute ranks
    rank_matrix = []
    for label, key, higher in RANK_METRICS:
        vals = {m: agg[m][key] for m in methods}
        if higher is None:
            # TriCR: closest to 1.0
            distances = {m: abs(v - 1.0) for m, v in vals.items()}
            sorted_m = sorted(distances.items(), key=lambda x: x[1])
        elif higher:
            sorted_m = sorted(vals.items(), key=lambda x: -x[1])
        else:
            sorted_m = sorted(vals.items(), key=lambda x: x[1])
        ranks = {m: i + 1 for i, (m, _) in enumerate(sorted_m)}
        rank_matrix.append(ranks)

    # Sort methods by average rank
    avg_ranks = {}
    for m in methods:
        avg_ranks[m] = np.mean([rm[m] for rm in rank_matrix])
    sorted_methods = sorted(methods, key=lambda m: avg_ranks[m])

    # Build matrix
    n_methods = len(sorted_methods)
    n_metrics = len(RANK_METRICS)
    matrix = np.zeros((n_methods, n_metrics))
    for j, rm in enumerate(rank_matrix):
        for i, m in enumerate(sorted_methods):
            matrix[i, j] = rm[m]

    # Add avg rank column
    avg_col = np.array([[avg_ranks[m]] for m in sorted_methods])
    matrix_ext = np.hstack([matrix, avg_col])

    fig, ax = plt.subplots(figsize=(12, 4.5))

    # Custom colormap: 1=dark green, 3=white, 5=dark red
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rank_cmap",
        ["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"],
        N=5
    )

    # Plot heatmap (only the rank columns, not avg)
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=1, vmax=5)

    # Cell annotations
    for i in range(n_methods):
        for j in range(n_metrics):
            rank = int(matrix[i, j])
            star = "★" if rank == 1 else str(rank)
            color = "white" if rank in [1, 5] else "black"
            fw = "bold" if rank == 1 else "normal"
            fs = FONT_SIZE + 1 if rank == 1 else FONT_SIZE
            ax.text(j, i, star, ha="center", va="center",
                    fontsize=fs, fontweight=fw, color=color)

    # Avg rank column (drawn as text to the right)
    for i, m in enumerate(sorted_methods):
        ar = avg_ranks[m]
        fw = "bold" if m == "tracekg" else "normal"
        ax.text(n_metrics + 0.3, i, f"{ar:.2f}", ha="center", va="center",
                fontsize=FONT_SIZE, fontweight=fw,
                color=METHOD_COLORS[m],
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=METHOD_COLORS[m], linewidth=1.5))

    # Labels
    metric_labels = [label for label, _, _ in RANK_METRICS]
    ax.set_xticks(list(range(n_metrics)) + [n_metrics + 0.3])
    ax.set_xticklabels(metric_labels + ["Avg\nRank"], fontsize=FONT_SIZE - 1)
    ax.set_yticks(range(n_methods))
    ax.set_yticklabels([METHOD_LABELS[m] for m in sorted_methods], fontsize=FONT_SIZE)

    # Highlight TRACE KG row
    trace_row = sorted_methods.index("tracekg")
    rect = mpatches.FancyBboxPatch(
        (-0.5, trace_row - 0.5), n_metrics, 1,
        boxstyle="round,pad=0", linewidth=2.5,
        edgecolor=METHOD_COLORS["tracekg"], facecolor="none", zorder=10
    )
    ax.add_patch(rect)

    ax.set_title("Per-Metric Rankings (★ = Best, 1–5 scale)", fontweight="bold", pad=12)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.12)
    cbar.set_ticks([1, 2, 3, 4, 5])
    cbar.set_ticklabels(["1\n(best)", "2", "3", "4", "5\n(worst)"])

    plt.tight_layout()

    path = FIG_OUT / "fig4_rank_heatmap.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 5: ACCURACY DECOMPOSITION — Where does accuracy come from?
# ============================================================

def fig5_accuracy_decomposition():
    """
    Stacked bar showing for each method:
      - Green: Genuine accuracy (EGU = Acc × Conn × (1-Leak))
      - Red: Accuracy from leakage (Acc × Conn × Leak)
      - Grey: Accuracy from unreachable fragments (Acc × (1-Conn))

    The message: AutoSchemaKG's tall bar is mostly red+grey.
    TRACE KG's bar is almost entirely green.
    """
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    x = np.arange(n)

    genuine = []    # EGU = Acc × Conn × (1-Leak)
    leaked = []     # Acc × Conn × Leak
    fragmented = [] # Acc × (1 - Conn)

    for m in methods:
        acc = agg[m]["ret_acc"]
        conn = agg[m]["conn"]
        leak = agg[m]["v4g"]

        g = acc * conn * (1 - leak)       # genuine graph-based
        l = acc * conn * leak             # from text copying
        f = acc * (1 - conn)              # from unreachable fragments

        genuine.append(g * 100)
        leaked.append(l * 100)
        fragmented.append(f * 100)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Stacked bars
    bars_g = ax.bar(x, genuine, color="#1a9641", edgecolor="black", linewidth=0.5,
                    label="Genuine Graph Retrieval (EGU)")
    bars_l = ax.bar(x, leaked, bottom=genuine, color="#CC3311", edgecolor="black",
                    linewidth=0.5, alpha=0.8, hatch="///",
                    label="From Verbatim Leakage")
    bars_f = ax.bar(x, fragmented, bottom=[g + l for g, l in zip(genuine, leaked)],
                    color="#BBBBBB", edgecolor="black", linewidth=0.5, alpha=0.7,
                    hatch="...", label="From Disconnected Fragments")

    # Total accuracy line
    totals = [g + l + f for g, l, f in zip(genuine, leaked, fragmented)]
    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, totals[i] + 1.5, f"{totals[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE, fontweight=fw)

    # Annotate genuine % inside green bar
    for i in range(n):
        if genuine[i] > 8:
            ax.text(i, genuine[i] / 2, f"{genuine[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 2, fontweight="bold", color="white")

    # Annotate leaked % inside red bar if big enough
    for i in range(n):
        if leaked[i] > 5:
            ax.text(i, genuine[i] + leaked[i] / 2, f"{leaked[i]:.1f}%",
                    ha="center", va="center", fontsize=FONT_SIZE - 2,
                    fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE)
    ax.set_ylabel("Retrieval Accuracy Decomposition (%)")
    ax.set_title("Where Does Retrieval Accuracy Come From?", fontweight="bold", fontsize=FONT_SIZE + 2)
    ax.legend(loc="upper right", fontsize=FONT_SIZE - 1, framealpha=0.9)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)

    # Bracket annotation for TRACE KG
    trace_idx = methods.index("tracekg")
    ax.annotate("", xy=(trace_idx, genuine[trace_idx] + 2),
                xytext=(trace_idx, -6),
                arrowprops=dict(arrowstyle="]-[", color=METHOD_COLORS["tracekg"],
                                linewidth=2.5, mutation_scale=8))
    ax.text(trace_idx, -9, f"{genuine[trace_idx]:.0f}% genuine",
            ha="center", fontsize=FONT_SIZE - 1, fontweight="bold",
            color=METHOD_COLORS["tracekg"])

    plt.tight_layout()

    path = FIG_OUT / "fig5_accuracy_decomposition.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# RUN ALL
# ============================================================

if __name__ == "__main__":
    print("Generating KDD figures (final v2)...\n")
    fig1_radar()
    fig2_composite_bars()
    fig3_summary_dashboard()
    fig4_rank_heatmap()
    fig5_accuracy_decomposition()
    print(f"\n✅ All 5 figures saved to: {FIG_OUT}")

#endregion#? 
