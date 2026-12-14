"""Superseded earlier MINE-1 figure iteration (v5.3), kept for provenance."""
#region:#?    visualization 3

"""
KDD-Ready Figures for TRACE KG Paper — MINE-1 Evaluation (Final)
=================================================================

Produces 3 publication-quality figures:

  Fig 1: Radar chart — multi-dimensional quality profile
  Fig 2: Composite metrics (EGU, RWA, SCI) with full names
  Fig 3: Summary dashboard — THE one figure that tells the whole story

Color palette: colorblind-safe academic palette.
All data from compression_analysis_v5.json.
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

METHOD_ORDER = ["tracekg", "autoschemakg", "graphrag", "openie", "kggen"]
METHOD_LABELS = {
    "tracekg": "TRACE KG",
    "autoschemakg": "AutoSchemaKG",
    "graphrag": "GraphRAG",
    "openie": "OpenIE",
    "kggen": "KGGen",
}

# Colorblind-safe academic palette (Okabe-Ito inspired)
METHOD_COLORS = {
    "tracekg":      "#0072B2",  # strong blue — protagonist
    "autoschemakg": "#E69F00",  # amber
    "graphrag":     "#882255",  # wine
    "openie":       "#44AA99",  # teal
    "kggen":        "#999999",  # neutral grey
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
# FIG 1: RADAR — Multi-dimensional quality profile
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
# FIG 2: COMPOSITE BARS — EGU / RWA / SCI with full names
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

        # Bold edge on TRACE KG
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

        # Title = short metric name, subtitle = full name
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
# FIG 3: SUMMARY DASHBOARD — The one figure that tells all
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

    # ── (a) Accuracy + Leakage overlay ──
    ax = axes[0, 0]
    acc = [agg[m]["ret_acc"] * 100 for m in methods]
    leak = [agg[m]["v4g"] * 100 for m in methods]

    ax.bar(x, acc, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85, label="Retrieval Accuracy")
    ax.bar(x, leak, color="#CC3311", alpha=0.40, hatch="///",
           edgecolor="#CC3311", linewidth=0.4, label="Verbatim Leakage")

    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, acc[i] + 1, f"{acc[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE - 2, fontweight=fw)
        if leak[i] > 3:
            ax.text(i, leak[i] / 2, f"{leak[i]:.0f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 2, color="#990000", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Retrieval Accuracy & Information Leakage", fontweight="bold")
    ax.legend(fontsize=FONT_SIZE - 2, loc="lower left", framealpha=0.9)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    # ── (b) TriCR deviation from 1.0 ──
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

    # ── (c) EGU — the single best composite metric ──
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

    # ── (d) Average Rank — THE PUNCHLINE ──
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

    # Gold star for #1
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
# RUN ALL
# ============================================================

if __name__ == "__main__":
    print("Generating KDD figures (final)...\n")
    fig1_radar()
    fig2_composite_bars()
    fig3_summary_dashboard()
    print(f"\n✅ All figures saved to: {FIG_OUT}")


#endregion#? 
