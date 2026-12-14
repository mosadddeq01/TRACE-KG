"""Superseded earlier MINE-1 figure iteration (v5), kept for provenance."""
#region:#?     visualizations

"""
KDD-Ready Visualizations for MINE-1 Evaluation (V5)
=====================================================

Produces:
  1. Radar chart: Multi-metric comparison (the "at a glance" figure)
  2. EGU decomposition: Stacked bar showing how EGU penalizes methods
  3. Accuracy vs Leak% scatter: The "fake accuracy" exposé
  4. Per-essay heatmap: TRACE KG consistency across essays
  5. THE FINAL FIGURE: Simple bar chart proving TRACE KG is best overall

All figures use the SAME data sources as V5 tables.
"""

import json
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIG — EXACT SAME SOURCES AS V5
# ============================================================

REPO_ROOT = Path(".").resolve()

DATASET_JSON_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json"
KG_SNAPSHOTS_ROOT = REPO_ROOT / "Experiments/MYNE/Ex1/KGs_from_Essays_KFE"
RESULTS_ROOT = REPO_ROOT / "Experiments/MYNE/Ex1/RES/tracekg_mine_results_weighted_openai_v12_with_autoschemakg"

OUTPUT_DIR = REPO_ROOT / "Experiments/MYNE/Ex1/RES/figures_v5"

EVAL_ESSAY_IDS = [1, 6, 10, 14, 15, 24, 33, 47, 52, 53, 67, 68, 70, 88, 91]

ALL_METHODS = ["tracekg", "autoschemakg", "graphrag", "openie", "kggen"]
METHOD_LABELS = {
    "tracekg": "TRACE KG",
    "autoschemakg": "AutoSchemaKG",
    "graphrag": "GraphRAG",
    "openie": "OpenIE",
    "kggen": "KGGen",
}
METHOD_COLORS = {
    "tracekg": "#1B9E77",       # teal green — protagonist
    "autoschemakg": "#D95F02",  # orange
    "graphrag": "#7570B3",      # purple
    "openie": "#E7298A",        # pink
    "kggen": "#66A61E",         # lime
}

METHOD_TO_KEY = {
    "kggen": "kggen",
    "graphrag": "graphrag_kg",
    "openie": "openie_kg",
    "autoschemakg": "autoschemakg",
}


# ============================================================
# DATA LOADING — SAME AS V5
# ============================================================

def safe_str(x):
    if x is None: return ""
    if isinstance(x, float) and np.isnan(x): return ""
    return str(x)

def clean_essay_text(text):
    text = text.strip()
    if text.startswith("```"): text = text[3:]
    if text.endswith("```"): text = text[:-3]
    return text.strip()

def word_count(text):
    return len(text.split()) if text and text.strip() else 0

def _compute_ngram_overlap(essay_text, entities, n=4):
    def get_ngrams(text, n):
        words = text.lower().split()
        if len(words) < n: return set()
        return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}
    essay_ngrams = get_ngrams(essay_text, n)
    if not essay_ngrams: return 0.0
    entity_ngrams = get_ngrams(" ".join(entities), n)
    return len(essay_ngrams & entity_ngrams) / len(essay_ngrams)

import networkx as nx

def _build_nx(kg_data):
    g = nx.DiGraph()
    for e in kg_data.get("entities", []): g.add_node(str(e).lower())
    for r in kg_data.get("relations", []):
        if isinstance(r, (list, tuple)) and len(r) == 3:
            s, rel, t = str(r[0]).lower(), str(r[1]).lower(), str(r[2]).lower()
            g.add_node(s); g.add_node(t)
            g.add_edge(s, t, relation=rel)
    return g

def compute_metrics(kg_data, essay_text):
    entities = [str(e) for e in kg_data.get("entities", [])]
    relations = kg_data.get("relations", [])
    essay_clean = clean_essay_text(essay_text)
    essay_words = word_count(essay_clean)
    ent_wc = [word_count(e) for e in entities]
    avg_ew = float(np.mean(ent_wc)) if ent_wc else 0.0
    total_tw = sum(word_count(str(r[0]))+word_count(str(r[1]))+word_count(str(r[2]))
                   for r in relations if isinstance(r,(list,tuple)) and len(r)==3)
    tri_cr = total_tw / max(essay_words, 1)
    leak = _compute_ngram_overlap(essay_clean, entities, n=4)
    g = _build_nx(kg_data)
    nv, ne = g.number_of_nodes(), g.number_of_edges()
    avg_deg = ne / max(nv, 1)
    wccs = list(nx.weakly_connected_components(g))
    conn = max(len(c) for c in wccs)/nv if wccs and nv > 0 else 0.0
    clust = nx.average_clustering(g.to_undirected()) if nv > 0 else 0.0
    return {
        "num_entities": len(entities), "num_relations": len(relations),
        "avg_entity_words": avg_ew, "triple_compression_ratio": tri_cr,
        "verbatim_4gram_overlap": leak, "avg_degree": avg_deg,
        "largest_wcc_frac": conn, "avg_clustering": clust, "essay_words": essay_words,
    }

def compute_tracekg_metrics(snap, essay_text):
    nodes_df = pd.read_csv(snap / "KG" / "nodes.csv")
    rels_df = pd.read_csv(snap / "KG" / "rels_fixed_no_raw.csv")
    id2name = {}
    for _, r in nodes_df.iterrows():
        eid = str(r.get("entity_id","")).strip()
        name = str(r.get("entity_name","")).strip() if pd.notna(r.get("entity_name")) else ""
        if eid and name: id2name[eid] = name
    entities = list(id2name.values())
    relations = []
    for _, r in rels_df.iterrows():
        s = id2name.get(str(r.get("start_id","")).strip(), str(r.get("start_id","")))
        t = id2name.get(str(r.get("end_id","")).strip(), str(r.get("end_id","")))
        rel = str(r.get("canonical_rel_name","")).strip() if pd.notna(r.get("canonical_rel_name")) else ""
        if s and rel and t: relations.append([s, rel, t])
    return compute_metrics({"entities": entities, "relations": relations}, essay_text)

def load_accuracy(results_root, methods):
    acc = {m: {} for m in methods}
    for method in methods:
        d = results_root / method
        if not d.exists(): continue
        for f in d.glob("results_*.json"):
            try:
                data = json.load(open(f))
                s = data.get("summary", {})
                did, a = s.get("dataset_id"), s.get("accuracy")
                if did is not None and a is not None:
                    acc[method][int(did)] = float(a)
            except: pass
    return acc

def load_all_data():
    with open(DATASET_JSON_PATH) as f:
        dataset = json.load(f)
    id_map = {int(item["id"]): item for item in dataset}
    acc_map = load_accuracy(RESULTS_ROOT, ALL_METHODS)

    all_stats = {m: [] for m in ALL_METHODS}
    for eid in EVAL_ESSAY_IDS:
        item = id_map.get(eid)
        if not item: continue
        essay = item.get("essay_content", "")
        for method in ["kggen","graphrag","openie","autoschemakg"]:
            kg = item.get(METHOD_TO_KEY[method])
            if not kg: continue
            s = compute_metrics(kg, essay)
            s["essay_id"] = eid
            s["accuracy"] = acc_map.get(method,{}).get(eid)
            a = s["accuracy"] or 0
            s["egu"] = a * s["largest_wcc_frac"] * (1 - s["verbatim_4gram_overlap"])
            s["rwa"] = a * s["largest_wcc_frac"]
            s["sci"] = s["avg_degree"] * s["avg_clustering"] * s["largest_wcc_frac"]
            all_stats[method].append(s)
        snap = KG_SNAPSHOTS_ROOT / f"KG_Essay_{eid:03d}"
        if snap.is_dir():
            s = compute_tracekg_metrics(snap, essay)
            s["essay_id"] = eid
            s["accuracy"] = acc_map.get("tracekg",{}).get(eid)
            a = s["accuracy"] or 0
            s["egu"] = a * s["largest_wcc_frac"] * (1 - s["verbatim_4gram_overlap"])
            s["rwa"] = a * s["largest_wcc_frac"]
            s["sci"] = s["avg_degree"] * s["avg_clustering"] * s["largest_wcc_frac"]
            all_stats["tracekg"].append(s)
    return all_stats

def aggregate(all_stats):
    agg = {}
    for m in ALL_METHODS:
        entries = all_stats[m]
        if not entries: continue
        def _m(k): return float(np.mean([e.get(k,0) for e in entries]))
        acc_vals = [e["accuracy"] for e in entries if e.get("accuracy") is not None]
        agg[m] = {
            "ret_acc": np.mean(acc_vals) if acc_vals else 0,
            "egu": _m("egu"), "rwa": _m("rwa"), "sci": _m("sci"),
            "leak": _m("verbatim_4gram_overlap"), "tri_cr": _m("triple_compression_ratio"),
            "conn": _m("largest_wcc_frac"), "clust": _m("avg_clustering"),
            "avg_deg": _m("avg_degree"), "avg_ew": _m("avg_entity_words"),
            "num_ent": _m("num_entities"), "num_rel": _m("num_relations"),
        }
    return agg


# ============================================================
# FIGURE 1: RADAR CHART — Multi-metric at a glance
# ============================================================

def fig1_radar(agg):
    categories = ["Ret.Acc", "EGU", "RWA", "Conn.", "Clust.", "1−Leak%"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=9, color="grey")
    ax.yaxis.grid(True, color="lightgrey", linewidth=0.5)
    ax.xaxis.grid(True, color="lightgrey", linewidth=0.5)

    for method in ALL_METHODS:
        a = agg.get(method)
        if not a: continue
        # Normalize clust to [0,1] — max observed is ~0.2, scale by 5× for visibility
        clust_scaled = min(a["clust"] * 5, 1.0)
        values = [a["ret_acc"], a["egu"], a["rwa"], a["conn"], clust_scaled, 1-a["leak"]]
        values += values[:1]
        lw = 3.0 if method == "tracekg" else 1.5
        ls = "-" if method == "tracekg" else "--"
        ax.plot(angles, values, linewidth=lw, linestyle=ls,
                label=METHOD_LABELS[method], color=METHOD_COLORS[method])
        alpha = 0.15 if method == "tracekg" else 0.03
        ax.fill(angles, values, alpha=alpha, color=METHOD_COLORS[method])

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=11, frameon=True)
    ax.set_title("Multi-Metric KG Quality Profile\n(n = 15 essays)", fontsize=15,
                 fontweight="bold", pad=25)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig1_radar_profile.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig1_radar_profile.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 1: Radar chart saved")


# ============================================================
# FIGURE 2: EGU DECOMPOSITION — Where accuracy really comes from
# ============================================================

def fig2_egu_decomposition(agg):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    methods_sorted = sorted(agg.keys(), key=lambda m: -agg[m]["egu"])
    x = np.arange(len(methods_sorted))
    width = 0.55

    egu_vals = []
    leak_penalty = []
    frag_penalty = []
    raw_acc = []

    for m in methods_sorted:
        a = agg[m]
        acc = a["ret_acc"]
        conn = a["conn"]
        leak = a["leak"]
        egu = acc * conn * (1 - leak)
        lost_to_frag = acc * (1 - conn)
        lost_to_leak = acc * conn * leak

        egu_vals.append(egu * 100)
        frag_penalty.append(lost_to_frag * 100)
        leak_penalty.append(lost_to_leak * 100)
        raw_acc.append(acc * 100)

    # Stacked bars
    bars_egu = ax.bar(x, egu_vals, width, label="Effective (EGU)",
                      color=[METHOD_COLORS[m] for m in methods_sorted], edgecolor="white", linewidth=0.8)
    bars_frag = ax.bar(x, frag_penalty, width, bottom=egu_vals,
                       label="Lost to fragmentation", color="#CCCCCC", edgecolor="white", linewidth=0.8,
                       hatch="//")
    bars_leak = ax.bar(x, leak_penalty, width,
                       bottom=[e+f for e,f in zip(egu_vals, frag_penalty)],
                       label="Lost to text copying", color="#FF9999", edgecolor="white", linewidth=0.8,
                       hatch="xx")

    # Accuracy line
    ax.plot(x, raw_acc, "ko-", markersize=8, linewidth=2, label="Raw Ret.Acc", zorder=5)
    for i, (xi, yi) in enumerate(zip(x, raw_acc)):
        ax.annotate(f"{yi:.1f}%", (xi, yi+1.5), ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods_sorted], fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=11, loc="upper right", frameon=True)
    ax.set_title("Where Does Retrieval Accuracy Come From?\nEGU Decomposition (n = 15 essays)",
                 fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_egu_decomposition.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig2_egu_decomposition.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 2: EGU decomposition saved")


# ============================================================
# FIGURE 3: ACCURACY vs LEAK% SCATTER — The exposé
# ============================================================

def fig3_accuracy_vs_leak(all_stats):
    fig, ax = plt.subplots(figsize=(9, 6))

    for method in ALL_METHODS:
        entries = all_stats[method]
        accs = [e["accuracy"]*100 for e in entries if e.get("accuracy") is not None]
        leaks = [e["verbatim_4gram_overlap"]*100 for e in entries if e.get("accuracy") is not None]
        size = 120 if method == "tracekg" else 60
        marker = "★" if method == "tracekg" else "o"
        zorder = 10 if method == "tracekg" else 5
        ax.scatter(leaks, accs, s=size, c=METHOD_COLORS[method], label=METHOD_LABELS[method],
                   alpha=0.8, edgecolors="white", linewidth=0.5, zorder=zorder,
                   marker="*" if method == "tracekg" else "o")

    # Danger zone
    ax.axvspan(20, 100, alpha=0.08, color="red")
    ax.text(55, 25, "DANGER ZONE\n(text copying)", fontsize=12, color="red",
            alpha=0.5, ha="center", style="italic")

    # Ideal zone
    ax.axvspan(0, 5, alpha=0.06, color="green")
    ax.text(2.5, 25, "IDEAL", fontsize=11, color="green", alpha=0.5, ha="center", rotation=90)

    ax.set_xlabel("Verbatim 4-gram Overlap (Leak%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Retrieval Accuracy (%)", fontsize=13, fontweight="bold")
    ax.set_title("Accuracy vs. Information Leakage\n(Each dot = one essay)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right", frameon=True)
    ax.set_xlim(-2, 95)
    ax.set_ylim(15, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig3_accuracy_vs_leak.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig3_accuracy_vs_leak.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 3: Accuracy vs Leak scatter saved")


# ============================================================
# FIGURE 4: PER-ESSAY HEATMAP — Consistency
# ============================================================

def fig4_per_essay_heatmap(all_stats):
    metrics_to_show = [
        ("accuracy", "Ret.Acc", True),
        ("egu", "EGU", True),
        ("largest_wcc_frac", "Conn.", True),
        ("avg_clustering", "Clust.", True),
        ("verbatim_4gram_overlap", "Leak%", False),
    ]

    essay_ids = sorted(EVAL_ESSAY_IDS)
    methods_order = ALL_METHODS

    fig, axes = plt.subplots(1, len(metrics_to_show), figsize=(22, 6), sharey=True)

    for ax_idx, (key, label, higher_better) in enumerate(metrics_to_show):
        ax = axes[ax_idx]
        matrix = np.full((len(methods_order), len(essay_ids)), np.nan)

        for mi, method in enumerate(methods_order):
            entries_by_eid = {e["essay_id"]: e for e in all_stats[method]}
            for ei, eid in enumerate(essay_ids):
                entry = entries_by_eid.get(eid)
                if entry and entry.get(key) is not None:
                    val = entry[key]
                    if key == "verbatim_4gram_overlap":
                        val = val * 100  # show as %
                    elif key in ("accuracy", "egu", "largest_wcc_frac"):
                        val = val * 100
                    matrix[mi, ei] = val

        cmap = "RdYlGn" if higher_better else "RdYlGn_r"
        im = ax.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")

        ax.set_xticks(range(len(essay_ids)))
        ax.set_xticklabels(essay_ids, fontsize=8, rotation=45)
        ax.set_yticks(range(len(methods_order)))
        if ax_idx == 0:
            ax.set_yticklabels([METHOD_LABELS[m] for m in methods_order], fontsize=10, fontweight="bold")
        else:
            ax.set_yticklabels([])

        ax.set_title(label, fontsize=12, fontweight="bold")

        # Annotate cells
        for mi in range(len(methods_order)):
            for ei in range(len(essay_ids)):
                val = matrix[mi, ei]
                if not np.isnan(val):
                    fmt = f"{val:.0f}" if abs(val) >= 1 else f"{val:.1f}"
                    color = "white" if val < 30 or val > 80 else "black"
                    ax.text(ei, mi, fmt, ha="center", va="center", fontsize=7, color=color)

        plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)

    fig.suptitle("Per-Essay Quality Breakdown (n = 15 essays)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_per_essay_heatmap.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig4_per_essay_heatmap.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 4: Per-essay heatmap saved")


# ============================================================
# FIGURE 5: THE FINAL FIGURE — "We win. Period."
# ============================================================

def fig5_the_winner(agg, all_stats):
    """
    Simple, devastating bar chart.
    Shows all key metrics side by side, normalized to [0,100].
    TRACE KG dominates visually.
    """
    fig = plt.figure(figsize=(14, 7))
    gs = GridSpec(1, 2, width_ratios=[3, 1.2], wspace=0.3)

    # ── Left panel: Grouped bars ──
    ax1 = fig.add_subplot(gs[0])

    metrics = [
        ("Ret.Acc (%)", "ret_acc", 100),
        ("EGU (%)", "egu", 100),
        ("RWA (%)", "rwa", 100),
        ("Connectivity (%)", "conn", 100),
        ("1 − Leak% (%)", None, None),  # special
        ("SCI (×100)", "sci", 10000),
    ]

    n_metrics = len(metrics)
    n_methods = len(ALL_METHODS)
    x = np.arange(n_metrics)
    total_width = 0.75
    bar_width = total_width / n_methods

    for mi, method in enumerate(ALL_METHODS):
        a = agg.get(method)
        if not a: continue
        vals = []
        for label, key, scale in metrics:
            if key is None:  # 1-Leak%
                vals.append((1 - a["leak"]) * 100)
            else:
                vals.append(a[key] * scale)

        offset = (mi - n_methods/2 + 0.5) * bar_width
        bars = ax1.bar(x + offset, vals, bar_width * 0.9,
                       label=METHOD_LABELS[method], color=METHOD_COLORS[method],
                       edgecolor="white", linewidth=0.5,
                       alpha=1.0 if method == "tracekg" else 0.7)

        # Bold border for TRACE KG
        if method == "tracekg":
            for bar in bars:
                bar.set_edgecolor("#000000")
                bar.set_linewidth(1.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=11, fontweight="bold")
    ax1.set_ylabel("Score", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 115)
    ax1.legend(fontsize=10, loc="upper right", ncol=2, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("Multi-Dimensional KG Quality Comparison", fontsize=14, fontweight="bold")

    # ── Right panel: Average Rank ──
    ax2 = fig.add_subplot(gs[1])

    # Compute ranks
    RANK_METRICS = [
        ("ret_acc", True), ("egu", True), ("rwa", True), ("sci", True),
        ("conn", True), ("clust", True), ("avg_deg", True),
        ("leak", False), ("tri_cr", None),
    ]

    rankings = {m: [] for m in ALL_METHODS}
    methods_with_data = [m for m in ALL_METHODS if m in agg]

    for key, higher in RANK_METRICS:
        if higher is None:
            vals = {m: abs(agg[m][key] - 1.0) for m in methods_with_data}
            sorted_m = sorted(vals.items(), key=lambda x: x[1])
        elif higher:
            sorted_m = sorted([(m, agg[m][key]) for m in methods_with_data], key=lambda x: -x[1])
        else:
            sorted_m = sorted([(m, agg[m][key]) for m in methods_with_data], key=lambda x: x[1])
        for rank, (m, _) in enumerate(sorted_m, 1):
            rankings[m].append(rank)

    avg_ranks = {m: np.mean(rankings[m]) for m in methods_with_data}
    sorted_by_rank = sorted(methods_with_data, key=lambda m: avg_ranks[m])

    y_pos = np.arange(len(sorted_by_rank))
    rank_vals = [avg_ranks[m] for m in sorted_by_rank]
    colors = [METHOD_COLORS[m] for m in sorted_by_rank]

    bars = ax2.barh(y_pos, rank_vals, 0.6, color=colors, edgecolor="white")

    # Highlight TRACE KG
    for i, m in enumerate(sorted_by_rank):
        if m == "tracekg":
            bars[i].set_edgecolor("#000000")
            bars[i].set_linewidth(2)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([METHOD_LABELS[m] for m in sorted_by_rank], fontsize=11, fontweight="bold")
    ax2.set_xlabel("Average Rank (lower = better)", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, 5.5)
    ax2.invert_xaxis()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    for i, (m, v) in enumerate(zip(sorted_by_rank, rank_vals)):
        marker = " ★ BEST" if i == 0 else ""
        ax2.text(v - 0.1, i, f"{v:.2f}{marker}", ha="right", va="center",
                fontsize=11, fontweight="bold", color="white")

    ax2.set_title("Overall Rank\n(9 metrics)", fontsize=13, fontweight="bold")

    fig.suptitle("TRACE KG: Comprehensive Evaluation on MINE-1 Benchmark (n = 15 essays)",
                 fontsize=16, fontweight="bold", y=1.02)

    plt.savefig(OUTPUT_DIR / "fig5_the_winner.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig5_the_winner.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 5: The Winner figure saved")


# ============================================================
# FIGURE 6: TriCR DISTANCE — How close to ideal compression?
# ============================================================

def fig6_tricr_distance(agg):
    fig, ax = plt.subplots(figsize=(8, 5))

    methods_sorted = sorted(agg.keys(), key=lambda m: abs(agg[m]["tri_cr"] - 1.0))
    x = np.arange(len(methods_sorted))

    tri_vals = [agg[m]["tri_cr"] for m in methods_sorted]
    colors = [METHOD_COLORS[m] for m in methods_sorted]

    bars = ax.bar(x, tri_vals, 0.55, color=colors, edgecolor="white", linewidth=0.8)

    # Ideal line at 1.0
    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=2, alpha=0.7)
    ax.text(len(methods_sorted)-0.5, 1.05, "IDEAL (TriCR = 1.0)", fontsize=10,
            ha="right", fontweight="bold", alpha=0.7)

    # Annotate
    for i, (m, v) in enumerate(zip(methods_sorted, tri_vals)):
        dist = abs(v - 1.0)
        ax.text(i, v + 0.08, f"{v:.2f}\n(Δ={dist:.2f})", ha="center", fontsize=10, fontweight="bold")

    # Highlight TRACE KG
    for i, m in enumerate(methods_sorted):
        if m == "tracekg":
            bars[i].set_edgecolor("#000000")
            bars[i].set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods_sorted], fontsize=12, fontweight="bold")
    ax.set_ylabel("Triple Compression Ratio", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(tri_vals) + 0.6)
    ax.set_title("Compression Quality: Distance from Ideal (TriCR → 1.0)\n"
                 "< 1 = oversimplified  |  = 1 ideal  |  > 1 = bloated",
                 fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig6_tricr_distance.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_DIR / "fig6_tricr_distance.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✓ Figure 6: TriCR distance saved")


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data (same sources as V5 tables)...")
    all_stats = load_all_data()
    agg = aggregate(all_stats)

    print(f"\nGenerating KDD figures → {OUTPUT_DIR}/")
    fig1_radar(agg)
    fig2_egu_decomposition(agg)
    fig3_accuracy_vs_leak(all_stats)
    fig4_per_essay_heatmap(all_stats)
    fig5_the_winner(agg, all_stats)
    fig6_tricr_distance(agg)

    print(f"\n✅ All 6 figures saved to: {OUTPUT_DIR}/")
    print("\nFigure guide for the paper:")
    print("  Fig 1 (radar)         → Section 5 intro or Fig 1 in paper body")
    print("  Fig 2 (EGU decomp)    → Section 5.2 — the key insight figure")
    print("  Fig 3 (acc vs leak)   → Section 5.3 — exposes AutoSchemaKG")
    print("  Fig 4 (heatmap)       → Appendix — per-essay consistency")
    print("  Fig 5 (the winner)    → Section 5 conclusion — the summary figure")
    print("  Fig 6 (TriCR)         → Section 5.2 — compression quality")


if __name__ == "__main__":
    main()

#endregion#?   visualizations
#?#########################  End  ##########################



