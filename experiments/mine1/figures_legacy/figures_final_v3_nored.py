"""Superseded earlier MINE-1 figure iteration (final v3, no-red variant), kept for provenance."""
#region:#?   5-2




"""
KDD-Ready Figures for TRACE KG Paper — MINE-1 Evaluation (Final v3)
=====================================================================

3 publication-quality figures, no redundancy:

  Fig 1: Radar — multi-dimensional quality profile
  Fig 2: Summary dashboard (4 panels) — the one figure that tells the story
  Fig 3: Accuracy decomposition — where does accuracy actually come from?

Design principles:
  - No duplicate information across figures
  - Radar = holistic overview, Dashboard = detailed evidence, Decomposition = the insight
  - Colorblind-safe Okabe-Ito palette with improved contrast
  - All data from compression_analysis_v5.json
  - No arrows, no per-essay data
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

# Okabe-Ito with improved contrast — kggen darker
METHOD_COLORS = {
    "tracekg":      "#0072B2",  # strong blue
    "autoschemakg": "#E69F00",  # amber
    "graphrag":     "#882255",  # wine
    "openie":       "#44AA99",  # teal
    "kggen":        "#555555",  # dark grey (was #999, now visible)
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
    """
    7 normalized metrics on a radar. TRACE KG = solid fill, others = dashed.
    Tells the story: TRACE KG is the only method that excels on ALL axes.
    """
    radar_metrics = [
        ("Retrieval\nAccuracy",  "ret_acc",  True),
        ("Effective Retrieval\nAccuracy",  "egu",  True),
        ("Structural\nCoherence", "sci",     True),
        ("Connectivity",          "conn",    True),
        ("Clustering",            "clust",   True),
        ("Compression\nQuality",  "tri_cr",  None),   # special: closest to 1.0
        ("Low Leakage",           "v4g",     False),
    ]

    methods = [m for m in METHOD_ORDER if m in agg]
    N = len(radar_metrics)

    # Extract raw values
    raw = {}
    for m in methods:
        vals = []
        for _, key, higher in radar_metrics:
            if higher is None:
                # TriCR: convert to "closeness to 1.0" score (max deviation ~3.6)
                vals.append(1.0 / (1.0 + abs(agg[m][key] - 1.0)))
            else:
                vals.append(agg[m][key])
        raw[m] = vals

    # Normalize to [0, 1]
    raw_arr = np.array([raw[m] for m in methods])
    norm = np.zeros_like(raw_arr)
    for j in range(N):
        col = raw_arr[:, j]
        mn, mx = col.min(), col.max()
        _, _, higher = radar_metrics[j]
        if mx - mn < 1e-9:
            norm[:, j] = 1.0
        elif higher is None:
            # Already transformed: higher = better
            norm[:, j] = (col - mn) / (mx - mn)
        elif higher:
            norm[:, j] = (col - mn) / (mx - mn)
        else:
            norm[:, j] = (mx - col) / (mx - mn)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    ax.set_facecolor("#FAFAFA")

    # Draw methods — TRACE KG last so it's on top
    draw_order = [m for m in methods if m != "tracekg"] + ["tracekg"]
    for m in draw_order:
        i = methods.index(m)
        vals = norm[i].tolist() + [norm[i][0]]
        is_trace = (m == "tracekg")
        lw = 3.0 if is_trace else 1.5
        ls = "-" if is_trace else "--"
        alpha_fill = 0.15 if is_trace else 0.0
        zorder = 10 if is_trace else 5
        marker = "o" if is_trace else None
        ms = 6 if is_trace else 0
        ax.plot(angles, vals, color=METHOD_COLORS[m], linewidth=lw, linestyle=ls,
                label=METHOD_LABELS[m], zorder=zorder, marker=marker, markersize=ms)
        if alpha_fill > 0:
            ax.fill(angles, vals, color=METHOD_COLORS[m], alpha=alpha_fill, zorder=4)

    labels = [lbl for lbl, _, _ in radar_metrics]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=FONT_SIZE - 0.5, linespacing=1.1)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "0.50", "", "1.00"], fontsize=FONT_SIZE - 2, color="grey")

    # Grid styling
    ax.yaxis.grid(True, color="#CCCCCC", linewidth=0.5)
    ax.xaxis.grid(True, color="#DDDDDD", linewidth=0.5)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), frameon=True,
              fancybox=True, shadow=False, edgecolor="#BBBBBB",
              fontsize=FONT_SIZE - 0.5)

    path = FIG_OUT / "fig1_radar.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 2: SUMMARY DASHBOARD — 4 panels, the complete evidence
# ============================================================

def fig2_summary_dashboard():
    """
    2×2 dashboard:
      (a) Accuracy + Leakage (single bar with leakage hatched inside)
      (b) TriCR deviation from ideal
      (c) Effective Retrieval Accuracy (= Acc × Conn × (1-Leak))
      (d) Overall quality ranking
    """
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    colors = [METHOD_COLORS[m] for m in methods]
    x = np.arange(n)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    for ax in axes.flat:
        ax.set_axisbelow(True)

    # ────────────────────────────────────────────────────
    # (a) Accuracy bars with leakage hatched overlay inside
    # ────────────────────────────────────────────────────
    ax = axes[0, 0]
    acc = [agg[m]["ret_acc"] * 100 for m in methods]
    leak = [agg[m]["v4g"] * 100 for m in methods]

    # Full accuracy bar
    ax.bar(x, acc, color=colors, edgecolor="black", linewidth=0.5, alpha=0.88)
    # Leakage hatched from bottom
    ax.bar(x, leak, color="#CC3311", alpha=0.55, hatch="///",
           edgecolor="#CC3311", linewidth=0.3)

    # Accuracy labels on top
    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(i, acc[i] + 1.5, f"{acc[i]:.1f}%", ha="center", va="bottom",
                fontsize=FONT_SIZE - 1, fontweight=fw, color="black")

    # Leakage labels inside the hatched area — white on colored highlight
    for i in range(n):
        if leak[i] >= 1.0:
            y_pos = min(leak[i] / 2, acc[i] * 0.4)
            y_pos = max(y_pos, 3)
            ax.text(i, y_pos, f"Leak: {leak[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 1.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#CC3311",
                              edgecolor="none", alpha=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Retrieval Accuracy & Verbatim Leakage", fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#AAAAAA", edgecolor="black", linewidth=0.5,
                       label="Retrieval Accuracy"),
        mpatches.Patch(facecolor="#CC3311", edgecolor="#CC3311", alpha=0.55,
                       hatch="///", label="Verbatim Leakage"),
    ]
    ax.legend(handles=legend_elements, fontsize=FONT_SIZE - 2,
              loc="lower right", framealpha=0.92)

    # Annotation below
    ax.text(0.5, -0.22,
            "Leakage = fraction of source text copied verbatim into entity strings (4-gram overlap)",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1.5, fontstyle="italic", color="#444444")

    # ───────────────────��────────────────────────────────
    # (b) TriCR deviation from ideal 1.0
    # ────────────────────────────────────────────────────
    ax = axes[0, 1]
    tricr = [agg[m]["tri_cr"] for m in methods]
    tricr_dev = [abs(t - 1.0) for t in tricr]

    bars = ax.barh(x, tricr_dev, color=colors, edgecolor="black", linewidth=0.5, height=0.55)

    for i in range(n):
        if tricr[i] > 1:
            note = "expansion"
        else:
            note = "loss"
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(tricr_dev[i] + 0.04, i, f"TriCR = {tricr[i]:.2f}  ({note})",
                va="center", fontsize=FONT_SIZE - 1.5, fontweight=fw, color="#333333")

    ax.set_yticks(x)
    ax.set_yticklabels(labels)
    ax.set_xlabel("|TriCR − 1.0|       lower = better compression")
    ax.set_title("(b) Triple Compression Ratio (ideal = 1.0)", fontweight="bold")
    ax.set_xlim(0, 3.5)
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    ax.text(0.5, -0.18,
            "TriCR = total triple words / essay words.  Values > 1 = KG larger than source text.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1.5, fontstyle="italic", color="#444444")

    # ────────────────────────────────────────────────────
    # (c) Effective Retrieval Accuracy
    # ────────────────────────────────────────────────────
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
        ax.text(i, egu[i] + egu_std[i] + 1.8, f"{egu[i]:.1f}%", ha="center",
                va="bottom", fontsize=FONT_SIZE - 1, fontweight=fw)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Effective Retrieval Accuracy (%)")
    ax.set_title("(c) Effective Retrieval Accuracy", fontweight="bold")
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    ax.text(0.5, -0.22,
            "Effective Ret. Acc. = Accuracy × Connectivity × (1 − Leakage)\n"
            "Accuracy from genuine graph retrieval, penalizing text copying and fragmentation.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1.5, fontstyle="italic", color="#444444",
            linespacing=1.4)

    # ────────────────────────────────────────────────────
    # (d) Overall quality ranking
    # ────────────────────────────────────────────────────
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
        ax.text(rv + 0.08, i, f"{rv:.2f}", va="center", fontsize=FONT_SIZE, fontweight=fw)

    # Gold star for #1
    ax.text(rank_vals[0] + 0.38, 0, "★", fontsize=16, va="center", ha="center",
            color="#DAA520", fontweight="bold")

    ax.set_yticks(np.arange(len(sorted_m)))
    ax.set_yticklabels(rank_labels, fontsize=FONT_SIZE)
    ax.set_xlabel("Average Rank (lower = better)")
    ax.set_title("(d) Overall Quality Ranking", fontweight="bold")
    ax.set_xlim(0, 5.0)
    ax.axvline(x=1, color="#0072B2", linestyle=":", alpha=0.25, linewidth=1)
    ax.text(1.08, len(sorted_m) - 0.15, "perfect", fontsize=FONT_SIZE - 2,
            color="#0072B2", fontstyle="italic", alpha=0.5)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    ax.text(0.5, -0.18,
            "Mean rank across 9 metrics: Ret.Acc, ERA, Conn., Clust., AvgDeg, Leak%, TriCR, SCI, RWA.\n"
            "Ranking methodology follows Demšar (JMLR, 2006).",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1.5, fontstyle="italic", color="#444444",
            linespacing=1.4)

    plt.tight_layout(h_pad=4.0, w_pad=2.5)

    path = FIG_OUT / "fig2_summary_dashboard.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIG 3: ACCURACY DECOMPOSITION — Where does accuracy come from?
# ============================================================

def fig3_accuracy_decomposition():
    """
    Stacked horizontal bar: each method's retrieval accuracy broken into:
      - Green: Genuine graph-based retrieval (Acc × Conn × (1-Leak))
      - Red:   From verbatim text leakage  (Acc × Conn × Leak)
      - Grey:  From disconnected subgraphs (Acc × (1-Conn))

    NOT redundant with dashboard: dashboard shows individual metrics,
    this figure shows how they INTERACT to produce the accuracy number.
    This is the "aha" moment figure.
    """
    methods = [m for m in METHOD_ORDER if m in agg]
    n = len(methods)
    labels = [METHOD_LABELS[m] for m in methods]
    y = np.arange(n)

    genuine = []
    leaked = []
    fragmented = []

    for m in methods:
        acc = agg[m]["ret_acc"]
        conn = agg[m]["conn"]
        leak = agg[m]["v4g"]

        g = acc * conn * (1 - leak) * 100
        l = acc * conn * leak * 100
        f = acc * (1 - conn) * 100

        genuine.append(g)
        leaked.append(l)
        fragmented.append(f)

    fig, ax = plt.subplots(figsize=(11, 5))

    # Stacked horizontal bars
    bars_g = ax.barh(y, genuine, height=0.6, color="#1a9641", edgecolor="black",
                     linewidth=0.5, label="Genuine Graph Retrieval")
    bars_l = ax.barh(y, leaked, left=genuine, height=0.6, color="#CC3311",
                     edgecolor="black", linewidth=0.5, alpha=0.80,
                     hatch="///", label="From Verbatim Leakage")
    g_plus_l = [g + l for g, l in zip(genuine, leaked)]
    bars_f = ax.barh(y, fragmented, left=g_plus_l, height=0.6,
                     color="#AAAAAA", edgecolor="black", linewidth=0.5,
                     alpha=0.70, hatch="...", label="From Disconnected Fragments")

    totals = [g + l + f for g, l, f in zip(genuine, leaked, fragmented)]

    # Total accuracy label at end of bar
    for i in range(n):
        fw = "bold" if methods[i] == "tracekg" else "normal"
        ax.text(totals[i] + 1.0, i, f"{totals[i]:.1f}%", va="center",
                fontsize=FONT_SIZE, fontweight=fw, color="#333333")

    # Genuine % inside green section
    for i in range(n):
        if genuine[i] > 12:
            ax.text(genuine[i] / 2, i, f"{genuine[i]:.1f}%", ha="center", va="center",
                    fontsize=FONT_SIZE - 1, fontweight="bold", color="white")

    # Leaked % inside red section
    for i in range(n):
        if leaked[i] > 8:
            ax.text(genuine[i] + leaked[i] / 2, i, f"{leaked[i]:.1f}%",
                    ha="center", va="center", fontsize=FONT_SIZE - 1.5,
                    fontweight="bold", color="white")

    # Fragmented % inside grey section
    for i in range(n):
        if fragmented[i] > 8:
            ax.text(g_plus_l[i] + fragmented[i] / 2, i, f"{fragmented[i]:.1f}%",
                    ha="center", va="center", fontsize=FONT_SIZE - 1.5,
                    fontweight="bold", color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FONT_SIZE)
    ax.set_xlabel("Retrieval Accuracy (%)", fontsize=FONT_SIZE)
    ax.set_xlim(0, 108)
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    ax.set_title("Retrieval Accuracy Decomposition: Where Does Performance Come From?",
                 fontweight="bold", fontsize=FONT_SIZE + 1)

    ax.legend(loc="lower right", fontsize=FONT_SIZE - 1, framealpha=0.92,
              edgecolor="#CCCCCC")

    # Highlight TRACE KG row
    trace_idx = methods.index("tracekg")
    rect = mpatches.FancyBboxPatch(
        (-1, trace_idx - 0.35), totals[trace_idx] + 2, 0.7,
        boxstyle="round,pad=0.1", linewidth=2.0,
        edgecolor=METHOD_COLORS["tracekg"], facecolor="none", zorder=10
    )
    ax.add_patch(rect)

    # Annotation
    ax.text(0.5, -0.15,
            "Genuine = Acc × Conn × (1−Leak).    "
            "Leakage = Acc × Conn × Leak.    "
            "Fragments = Acc × (1−Conn).",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_SIZE - 1, fontstyle="italic", color="#444444")

    plt.tight_layout()

    path = FIG_OUT / "fig3_accuracy_decomposition.pdf"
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
    fig2_summary_dashboard()
    fig3_accuracy_decomposition()
    print(f"\n✅ All 3 figures saved to: {FIG_OUT}")
    print("\nFigure roles:")
    print("  Fig 1 (Radar):          Holistic overview — TRACE KG covers the most area")
    print("  Fig 2 (Dashboard):      Detailed evidence — 4 complementary panels")
    print("  Fig 3 (Decomposition):  The insight — AutoSchemaKG's accuracy is mostly leaked/fragmented")
    
    
#endregion#? 
