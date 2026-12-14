"""Offline KG-quality analysis tables (V4).

Purpose:
    Compute post-hoc, offline knowledge-graph quality tables (V4) for the MINE-1
    methods using graph-structural statistics only (no LLM calls).

Inputs (files read):
    - The MINE-1 KGs for each method (TRACE-KG and baselines) under the repo root.

Outputs (files written):
    - KG-quality summary tables (V4).

External tools / baselines used:
    - networkx only (purely structural; no external LLM/API).

Environment:
    Set TRACE_KG_ROOT to the TRACE-KG repo root (defaults to the current directory).
"""
#region:#?       Post-hoc KG Quality Analysis for MINE-1 Evaluation — V4


"""
Post-hoc KG Quality Analysis for MINE-1 Evaluation  (V4)
=========================================================

Paper-ready analysis. Produces:
  - Table 1 (paper body): Retrieval accuracy + knowledge quality indicators
  - Table A1 (appendix): Graph structural properties
  - Table A2 (appendix): Per-essay breakdown

Changes from V3:
  - Replaced Density with AvgDeg (fairer across different |V|)
  - Replaced SchDiv with #RelTyp (avoids small-graph inflation artefact)
  - Split into body table + appendix tables
  - Added std dev columns (meaningful once n_essays > 2)

All metrics are computable offline — no LLM calls.

Usage:
    python TKG_Experiment_1_CompressionAnalysis.py
"""

import json
import os
import re
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set


# ============================================================
# 1. CONFIG
# ============================================================

REPO_ROOT = Path(".").resolve()

DATASET_JSON_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json"

if not DATASET_JSON_PATH.exists():
    DATASET_JSON_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset.json"
    print(f"[warn] Enriched dataset not found, falling back to: {DATASET_JSON_PATH}")

KG_SNAPSHOTS_ROOT = REPO_ROOT / "Experiments/MYNE/Ex1/KGs_from_Essays_KFE"
RESULTS_ROOT = REPO_ROOT / "Experiments/MYNE/Ex1/RES/tracekg_mine_results_weighted_openai_v12_with_autoschemakg"
OUTPUT_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/RES/compression_analysis_v4.json"
OUTPUT_TABLE_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/RES/compression_analysis_table_v4.txt"

EVAL_ESSAY_IDS: List[int]  = [1, 6, 10, 14, 15, 24, 33, 47, 52, 53, 67, 68, 70, 88, 91] # [1, 2, 10, 15, 24, 47, 52, 53, 67, 88, 91] #[1, 2]  # , 10, 15, 24, 47, 52, 53, 64, 67, 88, 91]

METHOD_TO_KEY = {
    "kggen":        "kggen",
    "graphrag":     "graphrag_kg",
    "openie":       "openie_kg",
    "autoschemakg": "autoschemakg",
}


# ============================================================
# 2. Core metric functions
# ============================================================

def clean_essay_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split()) if text and text.strip() else 0


def _compute_ngram_overlap(essay_text: str, entities: List[str], n: int = 4) -> float:
    """
    Fraction of the essay's n-grams that appear verbatim in entity strings.
    Based on n-gram overlap measures standard in text generation evaluation
    (Lin, 2004 — ROUGE).
    """
    def get_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
        words = text.lower().split()
        if len(words) < n:
            return set()
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    essay_ngrams = get_ngrams(essay_text, n)
    if not essay_ngrams:
        return 0.0

    all_entity_text = " ".join(entities)
    entity_ngrams = get_ngrams(all_entity_text, n)

    overlap = essay_ngrams & entity_ngrams
    return len(overlap) / len(essay_ngrams)


def _build_nx_from_kg_data(kg_data: Dict) -> nx.DiGraph:
    g = nx.DiGraph()
    for e in kg_data.get("entities", []):
        g.add_node(str(e).lower())
    for r in kg_data.get("relations", []):
        if isinstance(r, (list, tuple)) and len(r) == 3:
            s, rel, t = str(r[0]).lower(), str(r[1]).lower(), str(r[2]).lower()
            g.add_node(s)
            g.add_node(t)
            g.add_edge(s, t, relation=rel)
    return g


def compute_all_metrics(kg_data: Dict, essay_text: str) -> Dict[str, Any]:
    """
    Compute all metrics for one KG on one essay.
    """
    entities = [str(e) for e in kg_data.get("entities", [])]
    relations = kg_data.get("relations", [])

    essay_clean = clean_essay_text(essay_text)
    essay_words = word_count(essay_clean)

    # ── Entity granularity ──
    ent_word_counts = [word_count(e) for e in entities]
    avg_entity_words = float(np.mean(ent_word_counts)) if ent_word_counts else 0.0

    # ── Triple compression ──
    total_triple_words = 0
    for r in relations:
        if isinstance(r, (list, tuple)) and len(r) == 3:
            total_triple_words += word_count(str(r[0])) + word_count(str(r[1])) + word_count(str(r[2]))
    triple_compression_ratio = total_triple_words / max(essay_words, 1)

    # ── Verbatim overlap ──
    verbatim_4gram = _compute_ngram_overlap(essay_clean, entities, n=4)

    # ── Graph structure ──
    g = _build_nx_from_kg_data(kg_data)
    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()

    # Average degree: |E| / |V|  (Newman, 2003)
    avg_degree = n_edges / max(n_nodes, 1)

    # Density (for appendix)
    density = nx.density(g) if n_nodes > 0 else 0.0

    # Largest WCC fraction (Newman, 2003)
    wccs = list(nx.weakly_connected_components(g))
    num_wcc = len(wccs)
    largest_wcc_frac = max(len(c) for c in wccs) / n_nodes if wccs and n_nodes > 0 else 0.0

    # Average clustering coefficient (Watts & Strogatz, 1998)
    g_undir = g.to_undirected()
    avg_clustering = nx.average_clustering(g_undir) if n_nodes > 0 else 0.0

    # Unique relation types (absolute count)
    rel_types = set()
    for _, _, data in g.edges(data=True):
        rel = data.get("relation", "")
        if rel:
            rel_types.add(rel)
    num_rel_types = len(rel_types)

    # Schema diversity (for appendix — ratio form)
    schema_diversity = num_rel_types / max(n_edges, 1)

    return {
        "num_entities": len(entities),
        "num_relations": len(relations),
        "avg_entity_words": round(avg_entity_words, 2),
        "triple_compression_ratio": round(triple_compression_ratio, 4),
        "verbatim_4gram_overlap": round(verbatim_4gram, 4),
        "avg_degree": round(avg_degree, 2),
        "density": round(density, 6),
        "num_wcc": num_wcc,
        "largest_wcc_frac": round(largest_wcc_frac, 4),
        "avg_clustering": round(avg_clustering, 4),
        "num_rel_types": num_rel_types,
        "schema_diversity": round(schema_diversity, 4),
        "essay_words": essay_words,
    }


def compute_tracekg_metrics(snapshot_path: Path, essay_text: str) -> Dict[str, Any]:
    nodes_csv = snapshot_path / "KG" / "nodes.csv"
    rels_csv = snapshot_path / "KG" / "rels_fixed_no_raw.csv"

    if not nodes_csv.exists() or not rels_csv.exists():
        return {"error": f"Missing CSV files in {snapshot_path}"}

    nodes_df = pd.read_csv(nodes_csv)
    rels_df = pd.read_csv(rels_csv)

    id_to_name = {}
    for _, row in nodes_df.iterrows():
        eid = str(row.get("entity_id", "")).strip()
        name = str(row.get("entity_name", "")).strip() if pd.notna(row.get("entity_name")) else ""
        if eid and name:
            id_to_name[eid] = name

    entities = list(id_to_name.values())
    relations = []
    edges_set = set()
    for _, row in rels_df.iterrows():
        src_id = str(row.get("start_id", "")).strip()
        tgt_id = str(row.get("end_id", "")).strip()
        rel = str(row.get("canonical_rel_name", "")).strip() if pd.notna(row.get("canonical_rel_name")) else ""
        src_name = id_to_name.get(src_id, src_id)
        tgt_name = id_to_name.get(tgt_id, tgt_id)
        if src_name and rel and tgt_name:
            relations.append([src_name, rel, tgt_name])
            edges_set.add(rel)

    kg_data = {
        "entities": entities,
        "edges": sorted(edges_set),
        "relations": relations,
    }
    return compute_all_metrics(kg_data, essay_text)


# ============================================================
# 3. Load pre-computed accuracy
# ============================================================

def load_accuracy_from_results(
    results_root: Path, methods: List[str], essay_ids: List[int]
) -> Dict[str, Dict[int, float]]:
    acc_map: Dict[str, Dict[int, float]] = {m: {} for m in methods}

    for method in methods:
        method_dir = results_root / method
        if not method_dir.exists():
            print(f"  [accuracy] Directory not found: {method_dir}")
            continue
        found_files = sorted(method_dir.glob("results_*.json"))
        if not found_files:
            print(f"  [accuracy] No result files in: {method_dir}")
            continue

        for f in found_files:
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    data = json.load(fh)

                accuracy = None
                dataset_id = None

                if isinstance(data, dict):
                    summary = data.get("summary", {})
                    dataset_id = summary.get("dataset_id")
                    accuracy = summary.get("accuracy")
                elif isinstance(data, list):
                    for item in reversed(data):
                        if isinstance(item, dict) and "accuracy" in item:
                            acc_val = item["accuracy"]
                            if isinstance(acc_val, str):
                                acc_val = acc_val.strip().rstrip("%")
                                accuracy = float(acc_val) / 100.0
                            elif isinstance(acc_val, (int, float)):
                                accuracy = float(acc_val)
                            break

                if dataset_id is None:
                    fname = f.stem
                    digit_groups = re.findall(r'(\d+)', fname)
                    if digit_groups:
                        dataset_id = int(digit_groups[-1])

                if dataset_id is not None and accuracy is not None:
                    acc_map[method][int(dataset_id)] = float(accuracy)

            except Exception as e:
                print(f"  [accuracy] Error reading {f}: {e}")
                continue

        print(f"  [accuracy] {method}: loaded accuracy for {len(acc_map[method])} essays")

    return acc_map


# ============================================================
# 4. Aggregation helpers
# ============================================================

def _safe_mean(values: list) -> float:
    clean = [v for v in values if v is not None]
    return float(np.mean(clean)) if clean else 0.0


def _safe_std(values: list) -> float:
    clean = [v for v in values if v is not None]
    return float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0


def _fmt_mean_std(mean_val: float, std_val: float, n: int, fmt: str = ".1f",
                  pct: bool = False, mult100: bool = False) -> str:
    """Format as 'mean ± std' or just 'mean' if n < 3."""
    m = mean_val * 100 if mult100 else mean_val
    s = std_val * 100 if mult100 else std_val
    if pct:
        if n >= 3:
            return f"{m:{fmt}}% ± {s:{fmt}}"
        return f"{m:{fmt}}%"
    else:
        if n >= 3:
            return f"{m:{fmt}} ± {s:{fmt}}"
        return f"{m:{fmt}}"


# ============================================================
# 5. Main
# ============================================================

def run_analysis():
    print("=" * 80)
    print("MINE-1 KG Quality Analysis (V4)")
    print("=" * 80)

    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    id_to_item = {int(item["id"]): item for item in dataset if "id" in item}
    print(f"Loaded {len(id_to_item)} items from evaluation dataset")

    all_methods = ["kggen", "graphrag", "openie", "autoschemakg", "tracekg"]

    acc_map = load_accuracy_from_results(RESULTS_ROOT, all_methods, EVAL_ESSAY_IDS)

    all_stats: Dict[str, List[Dict[str, Any]]] = {m: [] for m in all_methods}

    for eid in EVAL_ESSAY_IDS:
        item = id_to_item.get(eid)
        if item is None:
            print(f"  [warn] essay_id={eid} not in dataset, skipping")
            continue

        essay_text = item.get("essay_content", "")

        for method in ["kggen", "graphrag", "openie", "autoschemakg"]:
            kg_key = METHOD_TO_KEY[method]
            kg_data = item.get(kg_key)
            if kg_data is None:
                continue
            stats = compute_all_metrics(kg_data, essay_text)
            stats["essay_id"] = eid
            stats["method"] = method
            stats["accuracy"] = acc_map.get(method, {}).get(eid, None)
            all_stats[method].append(stats)

        label = f"{eid:03d}"
        snap_path = KG_SNAPSHOTS_ROOT / f"KG_Essay_{label}"
        if snap_path.is_dir():
            stats = compute_tracekg_metrics(snap_path, essay_text)
            if "error" not in stats:
                stats["essay_id"] = eid
                stats["method"] = "tracekg"
                stats["accuracy"] = acc_map.get("tracekg", {}).get(eid, None)
                all_stats["tracekg"].append(stats)

    # ============================================================
    # 6. Aggregate
    # ============================================================

    agg = {}
    for method in all_methods:
        entries = all_stats[method]
        if not entries:
            continue

        def _m(key):
            return _safe_mean([e.get(key) for e in entries])
        def _s(key):
            return _safe_std([e.get(key) for e in entries])

        acc_vals = [e["accuracy"] for e in entries if e.get("accuracy") is not None]
        mean_acc = float(np.mean(acc_vals)) if acc_vals else 0.0
        std_acc = float(np.std(acc_vals, ddof=1)) if len(acc_vals) > 1 else 0.0

        agg[method] = {
            "n": len(entries),
            # Core
            "ret_acc": mean_acc,        "ret_acc_std": std_acc,
            "num_ent": _m("num_entities"), "num_ent_std": _s("num_entities"),
            "num_rel": _m("num_relations"), "num_rel_std": _s("num_relations"),
            "avg_ew": _m("avg_entity_words"), "avg_ew_std": _s("avg_entity_words"),
            "tri_cr": _m("triple_compression_ratio"), "tri_cr_std": _s("triple_compression_ratio"),
            "v4g": _m("verbatim_4gram_overlap"), "v4g_std": _s("verbatim_4gram_overlap"),
            # Structure
            "avg_deg": _m("avg_degree"), "avg_deg_std": _s("avg_degree"),
            "density": _m("density"), "density_std": _s("density"),
            "conn": _m("largest_wcc_frac"), "conn_std": _s("largest_wcc_frac"),
            "num_wcc": _m("num_wcc"), "num_wcc_std": _s("num_wcc"),
            "clust": _m("avg_clustering"), "clust_std": _s("avg_clustering"),
            "num_rel_types": _m("num_rel_types"), "num_rel_types_std": _s("num_rel_types"),
            "sch_div": _m("schema_diversity"), "sch_div_std": _s("schema_diversity"),
        }

    n_essays = len(EVAL_ESSAY_IDS)

    # ============================================================
    # 7. TABLE 1 — Paper body
    # ============================================================

    print("\n" + "=" * 115)
    print("TABLE 1: KG Quality Comparison on MINE-1 (Paper Body)")
    print("=" * 115)

    h1 = (
        f"{'Method':<16} | {'Ret.Acc':>7} | "
        f"{'|V|':>5} | {'|E|':>5} | {'AvgEW':>5} | "
        f"{'TriCR':>6} | {'Leak%':>6} | "
        f"{'AvgDeg':>6} | {'Conn.':>6} | {'Clust.':>6}"
    )
    print(h1)
    print("-" * len(h1))

    for method in all_methods:
        a = agg.get(method)
        if a is None:
            print(f"{method:<16} | {'N/A':>7} |")
            continue
        print(
            f"{method:<16} | "
            f"{a['ret_acc']*100:6.1f}% | "
            f"{a['num_ent']:5.0f} | "
            f"{a['num_rel']:5.0f} | "
            f"{a['avg_ew']:5.1f} | "
            f"{a['tri_cr']:6.3f} | "
            f"{a['v4g']*100:5.1f}% | "
            f"{a['avg_deg']:6.2f} | "
            f"{a['conn']*100:5.1f}% | "
            f"{a['clust']:6.4f}"
        )

    # ── Table 1 Legend ──
    print()
    print("  Ret.Acc   Retrieval Accuracy (%). Fraction of factual queries answerable from")
    print("            the retrieved KG subgraph (strict LLM judge, no world knowledge).")
    print("  |V|, |E|  Number of entities (nodes) and relation triples (directed edges).")
    print("  AvgEW     Mean words per entity. Atomic entities are 1–3 words; values >>5")
    print("            indicate sentence fragments stored as pseudo-entities.")
    print("  TriCR     Triple Compression Ratio: total triple words / essay words.")
    print("            <1 = genuine compression; >1 = KG is larger than the source text.")
    print("  Leak%     Verbatim 4-gram overlap between source essay and entity strings")
    print("            (cf. ROUGE n-gram overlap, Lin 2004). Quantifies information leakage.")
    print("  AvgDeg    Mean degree per node (|E|/|V|). Higher = more relations per entity,")
    print("            enabling richer context retrieval per hop (Newman, 2003).")
    print("  Conn.     Fraction of nodes in the largest weakly connected component.")
    print("            100% = fully connected graph; low values = fragmented knowledge")
    print("            islands unreachable during retrieval (Newman, 2003).")
    print("  Clust.    Average clustering coefficient (Watts & Strogatz, 1998). Probability")
    print("            that two neighbors of a node are themselves connected. Higher values")
    print("            = tighter local neighborhoods, benefiting multi-hop retrieval.")

    # ============================================================
    # 8. TABLE A1 — Appendix: Extended structural properties
    # ============================================================

    print("\n" + "=" * 110)
    print("TABLE A1: Extended Graph Structural Properties (Appendix)")
    print("=" * 110)

    ha1 = (
        f"{'Method':<16} | {'|V|':>5} | {'|E|':>5} | "
        f"{'Density':>8} | {'AvgDeg':>6} | "
        f"{'#WCC':>5} | {'Conn.':>6} | "
        f"{'Clust.':>6} | {'#RelTyp':>7} | {'SchDiv':>6}"
    )
    print(ha1)
    print("-" * len(ha1))

    for method in all_methods:
        a = agg.get(method)
        if a is None:
            continue
        print(
            f"{method:<16} | "
            f"{a['num_ent']:5.0f} | "
            f"{a['num_rel']:5.0f} | "
            f"{a['density']:8.4f} | "
            f"{a['avg_deg']:6.2f} | "
            f"{a['num_wcc']:5.0f} | "
            f"{a['conn']*100:5.1f}% | "
            f"{a['clust']:6.4f} | "
            f"{a['num_rel_types']:7.0f} | "
            f"{a['sch_div']:6.3f}"
        )

    print()
    print("  Density   |E| / (|V|×(|V|−1)). Edge saturation (Diestel, 2017). Note: sensitive")
    print("            to |V|; use AvgDeg for cross-method comparison of different-sized graphs.")
    print("  #WCC      Number of weakly connected components. 1 = single connected graph.")
    print("  #RelTyp   Count of unique predicate strings. Measures absolute vocabulary richness.")
    print("  SchDiv    #RelTyp / |E|. Normalized schema diversity. Note: inflated for small")
    print("            graphs — interpret alongside #RelTyp and |E| for context.")

    # ============================================================
    # 9. TABLE A2 — Appendix: Per-essay breakdown
    # ============================================================

    print("\n" + "=" * 115)
    print("TABLE A2: Per-Essay Breakdown (Appendix)")
    print("=" * 115)

    ha2 = (
        f"{'Method':<16} | {'EID':>4} | {'Acc%':>6} | "
        f"{'|V|':>5} | {'|E|':>5} | {'AvgEW':>5} | "
        f"{'TriCR':>6} | {'Leak%':>6} | "
        f"{'AvgDeg':>6} | {'Conn.':>6} | {'Clust.':>6}"
    )
    print(ha2)
    print("-" * len(ha2))

    for method in all_methods:
        for entry in all_stats.get(method, []):
            acc = entry.get("accuracy")
            acc_str = f"{acc*100:5.1f}%" if acc is not None else "  N/A "
            print(
                f"{method:<16} | "
                f"{entry.get('essay_id', '?'):4} | "
                f"{acc_str} | "
                f"{entry.get('num_entities', 0):5} | "
                f"{entry.get('num_relations', 0):5} | "
                f"{entry.get('avg_entity_words', 0):5.1f} | "
                f"{entry.get('triple_compression_ratio', 0):6.3f} | "
                f"{entry.get('verbatim_4gram_overlap', 0)*100:5.1f}% | "
                f"{entry.get('avg_degree', 0):6.2f} | "
                f"{entry.get('largest_wcc_frac', 0)*100:5.1f}% | "
                f"{entry.get('avg_clustering', 0):6.4f}"
            )

    # ============================================================
    # 10. Save
    # ============================================================

    output = {
        "config": {
            "eval_essay_ids": EVAL_ESSAY_IDS,
            "n_essays": n_essays,
            "dataset_path": str(DATASET_JSON_PATH),
            "snapshots_root": str(KG_SNAPSHOTS_ROOT),
            "results_root": str(RESULTS_ROOT),
        },
        "aggregate": agg,
        "per_essay": {m: entries for m, entries in all_stats.items()},
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nDetailed results saved to: {OUTPUT_PATH}")

    # Save all tables as text
    with open(OUTPUT_TABLE_PATH, "w", encoding="utf-8") as f:
        f.write("TABLE 1: KG Quality Comparison on MINE-1\n\n")
        f.write(h1 + "\n")
        f.write("-" * len(h1) + "\n")
        for method in all_methods:
            a = agg.get(method)
            if a is None:
                continue
            f.write(
                f"{method:<16} | "
                f"{a['ret_acc']*100:6.1f}% | "
                f"{a['num_ent']:5.0f} | "
                f"{a['num_rel']:5.0f} | "
                f"{a['avg_ew']:5.1f} | "
                f"{a['tri_cr']:6.3f} | "
                f"{a['v4g']*100:5.1f}% | "
                f"{a['avg_deg']:6.2f} | "
                f"{a['conn']*100:5.1f}% | "
                f"{a['clust']:6.4f}\n"
            )

        f.write(f"\n\nTABLE A1: Extended Graph Structural Properties\n\n")
        f.write(ha1 + "\n")
        f.write("-" * len(ha1) + "\n")
        for method in all_methods:
            a = agg.get(method)
            if a is None:
                continue
            f.write(
                f"{method:<16} | "
                f"{a['num_ent']:5.0f} | "
                f"{a['num_rel']:5.0f} | "
                f"{a['density']:8.4f} | "
                f"{a['avg_deg']:6.2f} | "
                f"{a['num_wcc']:5.0f} | "
                f"{a['conn']*100:5.1f}% | "
                f"{a['clust']:6.4f} | "
                f"{a['num_rel_types']:7.0f} | "
                f"{a['sch_div']:6.3f}\n"
            )

        f.write(f"\n\nTABLE A2: Per-Essay Breakdown\n\n")
        f.write(ha2 + "\n")
        f.write("-" * len(ha2) + "\n")
        for method in all_methods:
            for entry in all_stats.get(method, []):
                acc = entry.get("accuracy")
                acc_str = f"{acc*100:5.1f}%" if acc is not None else "  N/A "
                f.write(
                    f"{method:<16} | "
                    f"{entry.get('essay_id', '?'):4} | "
                    f"{acc_str} | "
                    f"{entry.get('num_entities', 0):5} | "
                    f"{entry.get('num_relations', 0):5} | "
                    f"{entry.get('avg_entity_words', 0):5.1f} | "
                    f"{entry.get('triple_compression_ratio', 0):6.3f} | "
                    f"{entry.get('verbatim_4gram_overlap', 0)*100:5.1f}% | "
                    f"{entry.get('avg_degree', 0):6.2f} | "
                    f"{entry.get('largest_wcc_frac', 0)*100:5.1f}% | "
                    f"{entry.get('avg_clustering', 0):6.4f}\n"
                )

    print(f"Tables saved to: {OUTPUT_TABLE_PATH}")


if __name__ == "__main__":
    run_analysis()

#endregion#?     Post-hoc KG Quality Analysis for MINE-1 Evaluation — V4
#?#########################  End  ##########################






