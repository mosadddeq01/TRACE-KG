"""Superseded earlier MINE-1 figure iteration (v5.2), kept for provenance."""
#region:#?     visualization 2

"""
KDD-Ready Figures for TRACE KG Paper — MINE-1 Evaluation
=========================================================

Produces 4 publication-quality figures:

  Fig 1: Radar chart — multi-dimensional quality profile per method
  Fig 2: Accuracy vs Leakage scatter — exposes AutoSchemaKG's copying
  Fig 3: EGU / RWA / SCI grouped bar chart — composite metrics head-to-head
  Fig 4: Summary dashboard — single figure that tells the whole story

All data loaded from compression_analysis_v5.json (V5 results).
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List

# ============================================================
# CONFIG
# ============================================================

REPO_ROOT = Path(".").resolve()
V5_JSON = REPO_ROOT / "Experiments/MYNE/Ex1/RES/compression_analysis_v5.json"
FIG_OUT = REPO_ROOT / "Experiments/MYNE/Ex1/RES/figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

# Method display config
METHOD_ORDER = ["tracekg", "autoschemakg", "graphrag", "openie", "kggen"]
METHOD_LABELS = {
    "tracekg": "TRACE KG",
    "autoschemakg": "AutoSchemaKG",
    "graphrag": "GraphRAG",
    "openie": "OpenIE",
    "kggen": "KGGen",
}
METHOD_COLORS = {
    "tracekg": "#1B9E77",       # teal-green — protagonist
    "autoschemakg": "#D95F02",  # orange
    "graphrag": "#7570B3",      # purple
    "openie": "#E7298A",        # pink
    "kggen": "#66A61E",         # olive
}
METHOD_MARKERS = {
    "tracekg": "D",
    "autoschemakg": "s",
    "graphrag": "^",
    "openie": "o",
    "kggen": "v",
}

DPI = 300
FONT_SIZE = 11

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "font.family": "sans-serif",
    "axes.titlesize": FONT_SIZE + 2,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE - 1,
    "legend.fontsize": FONT_SIZE - 1,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})


# ============================================================
# LOAD DATA
# ============================================================

with open(V5_JSON) as f:
    v5 = json.load(f)

agg = v5["aggregate"]


# ============================================================
# FIG 1: RADAR CHART — Multi-dimensional quality profile
# ============================================================

def fig1_radar():
    """
    Radar chart showing 7 normalized metrics per method.
    Immediately shows TRACE KG covers the largest area.
    """
    # Metrics: (label, agg_key, higher_is_better, display_transform)
    # All will be normalized to [0, 1] where 1 = best
    radar_metrics = [
        ("Ret. Accuracy",     "ret_acc",  True),
        ("EGU",               "egu",      True),
        ("RWA",               "rwa",      True),
        ("SCI",               "sci",      True),
        ("Connectivity",      "conn",     True),
        ("Clustering",        "clust",    True),
        ("Low Leakage",       "v4g",      False),   # invert: lower leak = better
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    N = len(radar_metrics)

    # Extract raw values
    raw = {}
    for m in methods:
        raw[m] = []
        for label, key, higher in radar_metrics:
            raw[m].append(agg[m][key])

    # Normalize each metric to [0, 1]
    raw_arr = np.array([raw[m] for m in methods])  # (n_methods, n_metrics)
    norm = np.zeros_like(raw_arr)
    for j, (label, key, higher) in enumerate(radar_metrics):
        col = raw_arr[:, j]
        mn, mx = col.min(), col.max()
        if mx - mn < 1e-9:
            norm[:, j] = 1.0
        else:
            if higher:
                norm[:, j] = (col - mn) / (mx - mn)
            else:
                norm[:, j] = (mx - col) / (mx - mn)  # invert

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for i, m in enumerate(methods):
        vals = norm[i].tolist() + [norm[i][0]]  # close
        lw = 2.8 if m == "tracekg" else 1.4
        alpha = 0.15 if m == "tracekg" else 0.0
        ax.plot(angles, vals, color=METHOD_COLORS[m], linewidth=lw,
                label=METHOD_LABELS[m], zorder=10 if m == "tracekg" else 5)
        if alpha > 0:
            ax.fill(angles, vals, color=METHOD_COLORS[m], alpha=alpha, zorder=4)

    labels = [lbl for lbl, _, _ in radar_metrics]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=FONT_SIZE)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=FONT_SIZE - 2, color="grey")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), frameon=True)
    ax.set_title("Multi-Dimensional KG Quality Profile", pad=25, fontweight="bold")

    path = FIG_OUT / "fig1_radar_quality_profile.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 2: SCATTER — Accuracy vs Leakage (the "exposé" plot)
# ============================================================

def fig2_accuracy_vs_leakage():
    """
    Scatter: x = Leak%, y = Ret.Acc.
    Bubble size = TriCR deviation from 1.0.
    Shows AutoSchemaKG's high accuracy comes from high leakage.
    TRACE KG: high accuracy, near-zero leakage.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    methods = [m for m in METHOD_ORDER if m in agg]

    for m in methods:
        x = agg[m]["v4g"] * 100  # Leak%
        y = agg[m]["ret_acc"] * 100  # Acc%
        tricr_dev = abs(agg[m]["tri_cr"] - 1.0)
        size = 80 + tricr_dev * 120  # bubble size proportional to TriCR deviation

        ax.scatter(x, y, s=size, c=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                   edgecolors="black", linewidths=0.8, zorder=10, label=METHOD_LABELS[m])

        # Label offset
        offsets = {
            "tracekg": (6, -3),
            "autoschemakg": (-8, -12),
            "graphrag": (6, -3),
            "openie": (6, 3),
            "kggen": (6, -3),
        }
        dx, dy = offsets.get(m, (5, 0))
        ax.annotate(METHOD_LABELS[m], (x, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=FONT_SIZE - 1, fontweight="bold",
                    color=METHOD_COLORS[m])

    # Draw the "ideal zone" — top-left corner
    ideal_rect = mpatches.FancyBboxPatch(
        (-1, 82), 8, 20, boxstyle="round,pad=0.5",
        facecolor="#1B9E77", alpha=0.08, edgecolor="#1B9E77",
        linestyle="--", linewidth=1.5
    )
    ax.add_patch(ideal_rect)
    ax.text(3, 98, "Ideal Zone\n(high acc, low leak)", fontsize=FONT_SIZE - 2,
            ha="center", va="top", color="#1B9E77", fontstyle="italic")

    ax.set_xlabel("Verbatim 4-gram Leakage (%)", fontweight="bold")
    ax.set_ylabel("Retrieval Accuracy (%)", fontweight="bold")
    ax.set_xlim(-2, 45)
    ax.set_ylim(35, 102)
    ax.axvline(x=5, color="grey", linestyle=":", alpha=0.4, linewidth=1)
    ax.text(5.5, 37, "5% leak threshold", fontsize=FONT_SIZE - 2,
            color="grey", fontstyle="italic", rotation=90, va="bottom")
    ax.set_title("Retrieval Accuracy vs. Information Leakage", fontweight="bold")
    ax.grid(True, alpha=0.2)

    # Bubble legend
    ax.text(0.98, 0.02, "Bubble size ∝ |TriCR − 1|",
            transform=ax.transAxes, fontsize=FONT_SIZE - 2,
            ha="right", va="bottom", fontstyle="italic", color="grey")

    path = FIG_OUT / "fig2_accuracy_vs_leakage.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 3: GROUPED BAR — EGU / RWA / SCI composites
# ============================================================

def fig3_composite_bars():
    """
    Grouped bar chart for the 3 composite metrics.
    Immediately shows TRACE KG dominates all three.
    """
    metrics = [
        ("EGU (%)", "egu", 100),
        ("RWA (%)", "rwa", 100),
        ("SCI",     "sci", 1),
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    n_methods = len(methods)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=False)

    for ax_idx, (label, key, mult) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [agg[m][key] * mult for m in methods]
        stds = [agg[m].get(f"{key}_std", 0) * mult for m in methods]
        colors = [METHOD_COLORS[m] for m in methods]
        labels = [METHOD_LABELS[m] for m in methods]

        bars = ax.bar(range(n_methods), vals, color=colors, edgecolor="black",
                      linewidth=0.6, yerr=stds, capsize=4, error_kw={"linewidth": 1})

        # Highlight TRACE KG bar
        trace_idx = methods.index("tracekg")
        bars[trace_idx].set_edgecolor("#1B9E77")
        bars[trace_idx].set_linewidth(2.5)

        # Value labels on bars
        for i, (v, s) in enumerate(zip(vals, stds)):
            if mult == 100:
                ax.text(i, v + s + 1, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=FONT_SIZE - 2, fontweight="bold" if methods[i] == "tracekg" else "normal")
            else:
                ax.text(i, v + s + 0.005, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=FONT_SIZE - 2, fontweight="bold" if methods[i] == "tracekg" else "normal")

        ax.set_xticks(range(n_methods))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=FONT_SIZE - 1)
        ax.set_title(label, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlim(-0.6, n_methods - 0.4)

    fig.suptitle("Composite Quality Metrics — Higher is Better", fontweight="bold", fontsize=FONT_SIZE + 2)
    plt.tight_layout()

    path = FIG_OUT / "fig3_composite_metrics_bars.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 4: SUMMARY DASHBOARD — The "one figure that tells all"
# ============================================================

def fig4_summary_dashboard():
    """
    2×2 dashboard:
      Top-left:     Accuracy bar with leakage overlay
      Top-right:    TriCR deviation (distance from ideal 1.0)
      Bottom-left:  Connectivity + Clustering stacked
      Bottom-right: Average Rank lollipop (the punchline)
    """
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    colors = [METHOD_COLORS[m] for m in methods]
    x = np.arange(n)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # ── (a) Accuracy + Leakage overlay ──
    ax = axes[0, 0]
    acc = [agg[m]["ret_acc"] * 100 for m in methods]
    leak = [agg[m]["v4g"] * 100 for m in methods]

    bars = ax.bar(x, acc, color=colors, edgecolor="black", linewidth=0.6, alpha=0.85, label="Ret. Accuracy")
    # Overlay leak as hatched portion from bottom
    ax.bar(x, leak, color="red", alpha=0.35, hatch="///", edgecolor="red", linewidth=0.5, label="Leakage (verbatim)")

    for i in range(n):
        ax.text(i, acc[i] + 1, f"{acc[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE - 2, fontweight="bold" if methods[i] == "tracekg" else "normal")
        if leak[i] > 2:
            ax.text(i, leak[i] / 2, f"{leak[i]:.0f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 2, color="darkred", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Retrieval Accuracy & Leakage", fontweight="bold")
    ax.legend(fontsize=FONT_SIZE - 2, loc="lower left")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.2)

    # ── (b) TriCR deviation from 1.0 ──
    ax = axes[0, 1]
    tricr = [agg[m]["tri_cr"] for m in methods]
    tricr_dev = [abs(t - 1.0) for t in tricr]
    bar_colors_dev = [METHOD_COLORS[m] for m in methods]

    bars = ax.barh(x, tricr_dev, color=bar_colors_dev, edgecolor="black", linewidth=0.6, height=0.6)
    # Mark actual TriCR value
    for i in range(n):
        direction = "▶" if tricr[i] > 1 else "◀"
        ax.text(tricr_dev[i] + 0.03, i, f"TriCR={tricr[i]:.2f} {direction}",
                va="center", fontsize=FONT_SIZE - 2,
                fontweight="bold" if methods[i] == "tracekg" else "normal")

    ax.set_yticks(x)
    ax.set_yticklabels(labels)
    ax.set_xlabel("|TriCR − 1.0|  (lower = better compression)")
    ax.set_title("(b) Compression Quality", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=1)
    ax.set_xlim(0, 3.2)
    ax.grid(axis="x", alpha=0.2)
    # Ideal marker
    ax.annotate("← Ideal", xy=(0.05, -0.7), fontsize=FONT_SIZE - 2, color="green", fontstyle="italic")

    # ── (c) Connectivity + Clustering ──
    ax = axes[1, 0]
    conn = [agg[m]["conn"] * 100 for m in methods]
    clust = [agg[m]["clust"] * 100 for m in methods]  # ×100 for display

    w = 0.35
    ax.bar(x - w/2, conn, w, color=colors, edgecolor="black", linewidth=0.6, alpha=0.85, label="Connectivity (%)")
    ax.bar(x + w/2, clust, w, color=colors, edgecolor="black", linewidth=0.6, alpha=0.45,
           hatch="...", label="Clustering (×100)")

    for i in range(n):
        ax.text(i - w/2, conn[i] + 1, f"{conn[i]:.0f}", ha="center", fontsize=FONT_SIZE - 2, va="bottom")
        ax.text(i + w/2, clust[i] + 0.5, f"{clust[i]:.1f}", ha="center", fontsize=FONT_SIZE - 2, va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage / Scaled Value")
    ax.set_title("(c) Graph Structure: Connectivity & Clustering", fontweight="bold")
    ax.legend(fontsize=FONT_SIZE - 2)
    ax.grid(axis="y", alpha=0.2)

    # ── (d) Average Rank — THE PUNCHLINE ──
    ax = axes[1, 1]
    ranks = v5.get("avg_ranks", {})
    # Sort by rank (best first)
    sorted_m = sorted([m for m in methods if m in ranks], key=lambda m: ranks[m])
    rank_vals = [ranks[m] for m in sorted_m]
    rank_labels = [METHOD_LABELS[m] for m in sorted_m]
    rank_colors = [METHOD_COLORS[m] for m in sorted_m]

    y_pos = np.arange(len(sorted_m))
    ax.barh(y_pos, rank_vals, color=rank_colors, edgecolor="black", linewidth=0.6, height=0.6)

    for i, (m, rv) in enumerate(zip(sorted_m, rank_vals)):
        fw = "bold" if m == "tracekg" else "normal"
        ax.text(rv + 0.05, i, f"{rv:.2f}", va="center", fontsize=FONT_SIZE, fontweight=fw)

    # Star for #1
    ax.text(rank_vals[0] - 0.15, 0, "★", fontsize=18, va="center", ha="center", color="gold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rank_labels, fontsize=FONT_SIZE)
    ax.set_xlabel("Average Rank (lower = better)")
    ax.set_title("(d) Overall Ranking Across All Metrics", fontweight="bold")
    ax.set_xlim(0, 5.2)
    ax.axvline(x=1, color="green", linestyle=":", alpha=0.4)
    ax.text(1.05, len(sorted_m) - 0.3, "perfect", fontsize=FONT_SIZE - 2, color="green", fontstyle="italic")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)

    fig.suptitle("MINE-1 Evaluation Summary: TRACE KG vs. Baselines",
                 fontweight="bold", fontsize=FONT_SIZE + 3, y=1.01)
    plt.tight_layout()

    path = FIG_OUT / "fig4_summary_dashboard.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# RUN ALL
# ============================================================

if __name__ == "__main__":
    print("Generating KDD figures...\n")
    fig1_radar()
    fig2_accuracy_vs_leakage()
    fig3_composite_bars()
    fig4_summary_dashboard()
    print(f"\nAll figures saved to: {FIG_OUT}")
    
    
#endregion#? 
