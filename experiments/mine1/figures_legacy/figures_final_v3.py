"""Superseded earlier MINE-1 figure iteration (final v3), kept for provenance."""
#region:#?   v5-1

"""
KDD-Ready Figures for TRACE KG Paper — MINE-1 Evaluation (Final v3)
=====================================================================

3 publication-quality figures:

  Fig 1: Radar — multi-dimensional quality profile
  Fig 2: Accuracy Decomposition — stacked bar (WHERE does accuracy come from?)
  Fig 3: Summary dashboard (4 panels)

Color palette: Okabe-Ito colorblind-safe.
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

METHOD_COLORS = {
    "tracekg":      "#0072B2",  # strong blue
    "autoschemakg": "#E69F00",  # amber
    "graphrag":     "#882255",  # wine
    "openie":       "#44AA99",  # teal
    "kggen":        "#332288",  # indigo (was grey — now visible)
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
        ("Retrieval\nAccuracy", "ret_acc",  True),
        ("Effective Retrieval\nAccuracy",   "egu",      True),
        ("Connectivity",  "conn",     True),
        ("Clustering",    "clust",    True),
        ("Avg. Degree",   "avg_deg",  True),
        ("Low Leakage",   "v4g",      False),
        ("Compression\nQuality",  "tri_cr",   None),  # special: closeness to 1.0
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    N = len(radar_metrics)

    # Extract raw values
    raw = {}
    for m in methods:
        row = []
        for _, key, higher in radar_metrics:
            if higher is None:
                # TriCR: convert to "closeness to 1.0" score (max 1.0 = perfect)
                val = 1.0 / (1.0 + abs(agg[m][key] - 1.0))
                row.append(val)
            else:
                row.append(agg[m][key])
        raw[m] = row

    raw_arr = np.array([raw[m] for m in methods])
    norm = np.zeros_like(raw_arr)
    for j, (_, _, higher) in enumerate(radar_metrics):
        col = raw_arr[:, j]
        mn, mx = col.min(), col.max()
        if mx - mn < 1e-9:
            norm[:, j] = 1.0
        else:
            if higher is None or higher is True:
                norm[:, j] = (col - mn) / (mx - mn)
            else:
                norm[:, j] = (mx - col) / (mx - mn)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    ax.set_facecolor("#FAFAFA")

    for i, m in enumerate(methods):
        vals = norm[i].tolist() + [norm[i][0]]
        lw = 3.0 if m == "tracekg" else 1.5
        ls = "-" if m == "tracekg" else "--"
        alpha_fill = 0.12 if m == "tracekg" else 0.0
        zorder = 10 if m == "tracekg" else 5
        marker = "o" if m == "tracekg" else None
        ms = 5 if m == "tracekg" else 0
        ax.plot(angles, vals, color=METHOD_COLORS[m], linewidth=lw, linestyle=ls,
                label=METHOD_LABELS[m], zorder=zorder, marker=marker, markersize=ms)
        if alpha_fill > 0:
            ax.fill(angles, vals, color=METHOD_COLORS[m], alpha=alpha_fill, zorder=4)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([lbl for lbl, _, _ in radar_metrics], fontsize=FONT_SIZE,
                       linespacing=1.1)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "0.50", "", "1.00"], fontsize=FONT_SIZE - 2, color="grey")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), frameon=True,
              fancybox=True, shadow=False, edgecolor="#CCCCCC")

    path = FIG_OUT / "fig1_radar_quality_profile.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 2: ACCURACY DECOMPOSITION — The "killer" figure
# ============================================================

def fig2_accuracy_decomposition():
    """
    Stacked bar decomposing each method's retrieval accuracy into:
      Green:  Effective Retrieval Accuracy = Acc × Conn × (1 − Leak)
      Red:    Accuracy from text copying    = Acc × Conn × Leak
      Grey:   Accuracy from disconnected KG = Acc × (1 − Conn)

    This is the figure that tells the story: AutoSchemaKG's 95% is hollow.
    TRACE KG's 90% is almost entirely genuine.
    """
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    x = np.arange(n)

    genuine = []
    leaked = []
    fragmented = []

    for m in methods:
        acc = agg[m]["ret_acc"]
        conn = agg[m]["conn"]
        leak = agg[m]["v4g"]

        g = acc * conn * (1 - leak)
        l = acc * conn * leak
        f = acc * (1 - conn)

        genuine.append(g * 100)
        leaked.append(l * 100)
        fragmented.append(f * 100)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Stacked bars
    ax.bar(x, genuine, color="#1a9641", edgecolor="black", linewidth=0.5,
           label="Effective Retrieval Accuracy (Acc × Conn × (1−Leak))")
    ax.bar(x, leaked, bottom=genuine, color="#CC3311", edgecolor="black",
           linewidth=0.5, alpha=0.85, hatch="///",
           label="From Verbatim Text Copying (Acc × Conn × Leak)")
    bottom2 = [g + l for g, l in zip(genuine, leaked)]
    ax.bar(x, fragmented, bottom=bottom2,
           color="#AAAAAA", edgecolor="black", linewidth=0.5, alpha=0.7,
           hatch="...", label="From Disconnected Fragments (Acc × (1−Conn))")

    # Total accuracy label on top
    totals = [g + l + f for g, l, f in zip(genuine, leaked, fragmented)]
    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, totals[i] + 1.5, f"{totals[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE + 1, fontweight=fw)

    # Label genuine % inside green bar
    for i in range(n):
        if genuine[i] > 10:
            ax.text(i, genuine[i] / 2, f"{genuine[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE, fontweight="bold", color="white")

    # Label leaked % inside red bar
    for i in range(n):
        if leaked[i] > 6:
            y_pos = genuine[i] + leaked[i] / 2
            ax.text(i, y_pos, f"{leaked[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE, fontweight="bold", color="white")

    # Label fragmented % inside grey bar
    for i in range(n):
        if fragmented[i] > 6:
            y_pos = genuine[i] + leaked[i] + fragmented[i] / 2
            ax.text(i, y_pos, f"{fragmented[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 1, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE + 1)
    ax.set_ylabel("Retrieval Accuracy Decomposition (%)", fontsize=FONT_SIZE + 1)
    ax.set_title("Where Does Retrieval Accuracy Come From?",
                 fontweight="bold", fontsize=FONT_SIZE + 3, pad=15)
    ax.legend(loc="upper right", fontsize=FONT_SIZE - 1, framealpha=0.95,
              edgecolor="#CCCCCC")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    path = FIG_OUT / "fig2_accuracy_decomposition.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 3: SUMMARY DASHBOARD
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

    # ── (a) Accuracy + Leakage overlay (single bar, leakage labels visible) ──
    ax = axes[0, 0]
    acc = [agg[m]["ret_acc"] * 100 for m in methods]
    leak = [agg[m]["v4g"] * 100 for m in methods]

    ax.bar(x, acc, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85,
           label="Retrieval Accuracy")
    ax.bar(x, leak, color="#CC3311", alpha=0.55, hatch="///",
           edgecolor="#CC3311", linewidth=0.5, label="Verbatim Leakage")

    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, acc[i] + 1.2, f"{acc[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE - 1, fontweight=fw, color="black")

    # Leakage labels — always visible
    for i in range(n):
        if leak[i] > 3:
            # Big leakage: label inside the red bar, white text
            ax.text(i, leak[i] / 2, f"{leak[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#CC3311",
                              edgecolor="none", alpha=0.8))
        elif leak[i] > 0.5:
            # Small leakage: label above the red bar with arrow
            ax.annotate(f"{leak[i]:.1f}%",
                        xy=(i, leak[i]), xytext=(i + 0.3, leak[i] + 12),
                        fontsize=FONT_SIZE - 1, fontweight="bold", color="#CC3311",
                        arrowprops=dict(arrowstyle="-|>", color="#CC3311", linewidth=1.2),
                        ha="center", va="bottom")
        else:
            # Near-zero: small text above
            ax.text(i, 3, f"{leak[i]:.1f}%", ha="center", va="bottom",
                    fontsize=FONT_SIZE - 2, color="#CC3311", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Retrieval Accuracy & Information Leakage", fontweight="bold")
    ax.legend(fontsize=FONT_SIZE - 2, loc="lower left", framealpha=0.9)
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

    # ── (c) Effective Retrieval Accuracy ──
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
    ax.set_ylabel("ERA (%)")
    ax.set_title("(c) Effective Retrieval Accuracy", fontweight="bold")
    ax.text(0.5, -0.28, "ERA = Accuracy × Connectivity × (1 − Leakage)",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1, fontstyle="italic", color="#444444")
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
    ax.set_xlabel("Average Rank Across All Metrics (lower = better)")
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
    print("Generating KDD figures (final v3)...\n")
    fig1_radar()
    fig2_accuracy_decomposition()
    fig3_summary_dashboard()
    print(f"\n✅ All 3 figures saved to: {FIG_OUT}")
    
    
    
#endregion#? 
