"""Aggregate schema-evaluation CSVs into figures and LaTeX tables.

Purpose:
    Post-process the schema-evaluation outputs (summary/by-rel/by-concept CSVs)
    across one or more ontologies and generate KDD-ready figures and LaTeX
    tables plus cross-ontology aggregate metrics.

Inputs:
    - Schema-evaluation output directories produced by
      eval_schema_trace_vs_ref.py.

Outputs:
    - Figures (matplotlib), LaTeX tables, and cross_ontology_metrics.json.

External tools / datasets:
    - matplotlib for figures; standard library for CSV/JSON aggregation.
"""
from __future__ import annotations

#region:#?     KDD-Ready Post-SchemaEval Reporting (v6 — Fix notebook _i collision)

"""
KDD-Ready Post-SchemaEval Reporting — v6
────────────────────────────────────────
Fixes:
  (1) Jupyter/IPython reserves `_i` / `_ii` / `_iii` as input-history strings.
      Defining a function named `_i` will eventually be overwritten, causing:
         TypeError: 'str' object is not callable
      → v6 renames `_i` to `safe_int` (and updates all callsites).
  (2) Normalizes summary.csv split keys to lowercase ("test", "all").
  (3) Fixes LaTeX tabular column mismatch in cross-ontology table.
  (4) Guards judgement donut chart against total==0 (division by zero).
"""

import csv, json, math
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import Counter, defaultdict

# ────────────────────────────────────────────────
# IO helpers
# ────────────────────────────────────────────────
def read_csv(p: Path) -> List[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def read_jsonl(p: Path) -> List[dict]:
    out: List[dict] = []
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out

def read_json(p: Path) -> Any:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8", errors="replace"))

def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")

# ────────────────────────────────────────────────
# Parsing / formatting helpers
# ────────────────────────────────────────────────
def safe_float(x, default: Optional[float] = 0.0) -> Optional[float]:
    """Safe float parse. If default=None, returns None on parse failure."""
    try:
        if x is None:
            return default
        s = str(x).strip()
        if s in ("", "nan", "None"):
            return default
        return float(s)
    except Exception:
        return default

def safe_int(x, default: int = 0) -> int:
    """Safe int parse. (Avoid naming this `_i` in notebooks.)"""
    try:
        if x is None:
            return default
        s = str(x).strip()
        if s in ("", "nan", "None"):
            return default
        return int(float(s))
    except Exception:
        return default

def clamp_nonneg(x: float) -> float:
    return x if x >= 0 else 0.0

def fmt_pct(v: Optional[float], digits: int = 1) -> str:
    """Format 0..1 float as 'XX.X%'. None -> em dash."""
    if v is None:
        return "—"
    return f"{v*100:.{digits}f}%"

def fmt_dec(v: Optional[float], digits: int = 3) -> str:
    """Format float as '0.XXX'. None -> em dash."""
    if v is None:
        return "—"
    return f"{v:.{digits}f}"

def latex_pct(v: float) -> str:
    """LaTeX percentage."""
    return f"{v*100:.1f}\\%"

# ────────────────────────────────────────────────
# Data loader for one ontology
# ────────────────────────────────────────────────
def load_eval_data(eval_dir: Path) -> dict:
    """Load all SchemaEval outputs for one ontology into a dict."""
    ed = Path(eval_dir).resolve()

    summary_rows = read_csv(ed / "summary.csv")
    by_split: Dict[str, dict] = {}
    for r in summary_rows:
        sp = (r.get("split") or r.get("Split") or r.get("SPLIT") or "").strip().lower()
        if sp:
            by_split[sp] = r

    return {
        "eval_dir": ed,
        "summary_by_split": by_split,
        "by_rel": read_csv(ed / "by_relation.csv"),
        "by_con": read_csv(ed / "by_concept.csv"),
        "rel_records": read_jsonl(ed / "llm_relation_records.jsonl"),
        "con_records": read_jsonl(ed / "llm_concept_records.jsonl"),
        "summary_json": read_json(ed / "summary.json") or {},
    }

# ────────────────────────────────────────────────
# Extract clean metrics dict from one split row
# ────────────────────────────────────────────────
def extract_metrics(split_row: dict, by_rel: List[dict], by_con: List[dict]) -> dict:
    """Pull all metrics from a summary.csv row into a clean dict."""
    r = split_row or {}
    return {
        "n_ref_rel_total": safe_int(r.get("n_ref_relations_total")),
        "n_ref_con_total": safe_int(r.get("n_ref_concepts_total")),
        "n_active_rel": safe_int(r.get("n_active_ref_relations")),
        "n_active_con": safe_int(r.get("n_active_ref_concepts_anchored")),

        "rel_cov_exact": safe_float(r.get("rel_cov_exact_w")),
        "rel_cov_compat": safe_float(r.get("rel_cov_compat_w")),
        "rel_cov_gen": safe_float(r.get("rel_cov_gen_w")),
        "rel_hits_k": safe_float(r.get("rel_hits@k_compat_w")),
        "rel_mrr_k": safe_float(r.get("rel_mrr@k_compat_w")),
        "rel_prec_compat": safe_float(r.get("rel_candidate_precision_compat")),
        "rel_refine": safe_float(r.get("rel_refinement_rate_only_narrower_w")),

        "con_cov_exact": safe_float(r.get("con_cov_exact_w")),
        "con_cov_compat": safe_float(r.get("con_cov_compat_w")),
        "con_cov_gen": safe_float(r.get("con_cov_gen_w")),
        "con_hits_k": safe_float(r.get("con_hits@k_compat_w")),
        "con_mrr_k": safe_float(r.get("con_mrr@k_compat_w")),
        "con_prec_compat": safe_float(r.get("con_candidate_precision_compat")),
        "con_refine": safe_float(r.get("con_refinement_rate_only_narrower_w")),

        "dr_acc": safe_float(r.get("rel_dr_acc_any_direction_w")),
        "dr_n_compared": safe_int(r.get("rel_dr_n_compared")),
        "dr_same": safe_int(r.get("rel_dr_same_dir_hits")),
        "dr_inv": safe_int(r.get("rel_dr_inverse_dir_hits")),
    }

# ================================================================
#  TABLE 1 — Schema Alignment Summary (per ontology, BOTH splits)
# ================================================================
def make_table1(ont_key: str, data: dict) -> str:
    s = data["summary_by_split"]
    test_m = extract_metrics(s.get("test", {}), data["by_rel"], data["by_con"])
    all_m  = extract_metrics(s.get("all", {}),  data["by_rel"], data["by_con"])

    W = 76
    lines: List[str] = []
    lines.append("=" * W)
    lines.append(f"  Table 1: Schema Alignment — {ont_key}")
    lines.append("  Schema induced from train.  Evaluated on test & all splits.")
    lines.append("=" * W)
    lines.append(f"  {'':40s} {'Test':>14s} {'All':>14s}")
    lines.append("  " + "-" * (W - 4))

    def row(label: str, t: str, a: str):
        lines.append(f"  {label:40s} {t:>14s} {a:>14s}")

    # --- Counts ---
    row("Active / Total REF Relations",
        f"{test_m['n_active_rel']}/{test_m['n_ref_rel_total']}",
        f"{all_m['n_active_rel']}/{all_m['n_ref_rel_total']}")
    row("Active / Total REF Concepts",
        f"{test_m['n_active_con']}/{test_m['n_ref_con_total']}",
        f"{all_m['n_active_con']}/{all_m['n_ref_con_total']}")
    lines.append("")

    # --- Relation metrics ---
    rel_narrow_test = clamp_nonneg((test_m["rel_cov_compat"] or 0.0) - (test_m["rel_cov_exact"] or 0.0))
    rel_narrow_all  = clamp_nonneg((all_m["rel_cov_compat"] or 0.0)  - (all_m["rel_cov_exact"] or 0.0))

    row("Relation Coverage (Compat)", fmt_pct(test_m["rel_cov_compat"]), fmt_pct(all_m["rel_cov_compat"]))
    row("  of which Exact (Equivalent)", fmt_pct(test_m["rel_cov_exact"]), fmt_pct(all_m["rel_cov_exact"]))
    row("  of which Narrower only", fmt_pct(rel_narrow_test), fmt_pct(rel_narrow_all))
    row("Relation MRR@K", fmt_dec(test_m["rel_mrr_k"]), fmt_dec(all_m["rel_mrr_k"]))
    row("Relation Candidate Precision", fmt_pct(test_m["rel_prec_compat"]), fmt_pct(all_m["rel_prec_compat"]))
    lines.append("")

    # --- Concept metrics ---
    con_narrow_test = clamp_nonneg((test_m["con_cov_compat"] or 0.0) - (test_m["con_cov_exact"] or 0.0))
    con_narrow_all  = clamp_nonneg((all_m["con_cov_compat"] or 0.0)  - (all_m["con_cov_exact"] or 0.0))

    row("Concept Coverage (Compat)", fmt_pct(test_m["con_cov_compat"]), fmt_pct(all_m["con_cov_compat"]))
    row("  of which Exact (Equivalent)", fmt_pct(test_m["con_cov_exact"]), fmt_pct(all_m["con_cov_exact"]))
    row("  of which Narrower only", fmt_pct(con_narrow_test), fmt_pct(con_narrow_all))
    row("Concept MRR@K", fmt_dec(test_m["con_mrr_k"]), fmt_dec(all_m["con_mrr_k"]))
    row("Concept Candidate Precision", fmt_pct(test_m["con_prec_compat"]), fmt_pct(all_m["con_prec_compat"]))
    lines.append("")

    # --- Domain/Range ---
    row("Domain/Range Accuracy", fmt_pct(test_m["dr_acc"]), fmt_pct(all_m["dr_acc"]))

    lines.append("=" * W)
    lines.append("  Coverage = Equivalent + valid Narrower (direction-relaxed).")
    lines.append("  Weighted by gold-triple frequency per split.  GPT-5.1 judge.")
    return "\n".join(lines)

# ================================================================
#  TABLE 2 — Granularity Analysis (per ontology)
# ================================================================
def make_table2(ont_key: str, data: dict) -> str:
    s = data["summary_by_split"]
    t = extract_metrics(s.get("test", {}), data["by_rel"], data["by_con"])
    a = extract_metrics(s.get("all", {}),  data["by_rel"], data["by_con"])

    W = 78
    lines: List[str] = []
    lines.append("=" * W)
    lines.append(f"  Table 2: Granularity Analysis — {ont_key}")
    lines.append("=" * W)
    lines.append(f"  {'Tier':<18s} {'Rel(Test)':>10s} {'Rel(All)':>10s} {'Con(Test)':>10s} {'Con(All)':>10s}")
    lines.append("  " + "-" * (W - 4))

    def row(label: str, rt: str, ra: str, ct: str, ca: str):
        lines.append(f"  {label:<18s} {rt:>10s} {ra:>10s} {ct:>10s} {ca:>10s}")

    row("Exact",  fmt_pct(t["rel_cov_exact"]),  fmt_pct(a["rel_cov_exact"]),
                 fmt_pct(t["con_cov_exact"]),  fmt_pct(a["con_cov_exact"]))
    row("Compat", fmt_pct(t["rel_cov_compat"]), fmt_pct(a["rel_cov_compat"]),
                 fmt_pct(t["con_cov_compat"]), fmt_pct(a["con_cov_compat"]))
    row("Gen",    fmt_pct(t["rel_cov_gen"]),    fmt_pct(a["rel_cov_gen"]),
                 fmt_pct(t["con_cov_gen"]),    fmt_pct(a["con_cov_gen"]))
    lines.append("  " + "-" * (W - 4))

    row("Compat−Exact",
        fmt_pct(clamp_nonneg((t["rel_cov_compat"] or 0.0) - (t["rel_cov_exact"] or 0.0))),
        fmt_pct(clamp_nonneg((a["rel_cov_compat"] or 0.0) - (a["rel_cov_exact"] or 0.0))),
        fmt_pct(clamp_nonneg((t["con_cov_compat"] or 0.0) - (t["con_cov_exact"] or 0.0))),
        fmt_pct(clamp_nonneg((a["con_cov_compat"] or 0.0) - (a["con_cov_exact"] or 0.0))),
    )
    row("Refinement Rate", fmt_pct(t["rel_refine"]), fmt_pct(a["rel_refine"]),
                         fmt_pct(t["con_refine"]), fmt_pct(a["con_refine"]))
    lines.append("=" * W)
    return "\n".join(lines)

# ================================================================
#  TABLE A1 — Per-Relation (per ontology, appendix)
# ================================================================
def make_table_a1(ont_key: str, data: dict) -> str:
    by_rel = data["by_rel"]
    if not by_rel:
        return "(No by_relation.csv data)"

    wcol = "active_weight_test"
    if wcol not in by_rel[0]:
        wc = [c for c in by_rel[0].keys() if c.startswith("active_weight_")]
        wcol = wc[0] if wc else None

    rows = sorted(by_rel, key=lambda r: safe_int(r.get(wcol, 0)), reverse=True)

    lines = [
        "=" * 95,
        f"  Table A1: Per-Relation — {ont_key}",
        "=" * 95,
        f"  {'REF Relation':<25s} {'w':>5s} {'Exact':>6s} {'Compat':>7s} {'Rank':>5s} {'#Eq':>4s} {'#Nar':>5s}",
        "  " + "-" * 58,
    ]
    for r in rows:
        lbl = r.get("ref_label", "") or ""
        w   = safe_int(r.get(wcol, 0))
        ce  = "✓" if safe_int(r.get("covered_exact")) else "✗"
        cc  = "✓" if safe_int(r.get("covered_compat")) else "✗"
        rk  = r.get("first_rank_compat", "") or "—"
        neq = safe_int(r.get("n_equivalent_usable"))
        nar = safe_int(r.get("n_compat_usable")) - neq
        mark = "" if w > 0 else " (inactive)"
        lines.append(f"  {lbl:<25s} {w:>5d} {ce:>6s} {cc:>7s} {rk:>5s} {neq:>4d} {nar:>5d}{mark}")

    active = [r for r in rows if safe_int(r.get(wcol, 0)) > 0]
    n_a = len(active)
    nc = sum(1 for r in active if safe_int(r.get("covered_compat")))
    lines.append("  " + "-" * 58)
    lines.append(f"  Active: {n_a}   Covered (Compat): {nc}/{n_a if n_a else 0}")
    lines.append("=" * 95)
    return "\n".join(lines)

# ================================================================
#  TABLE A2 — Per-Concept (per ontology, appendix)
# ================================================================
def make_table_a2(ont_key: str, data: dict) -> str:
    by_con = data["by_con"]
    con_rec = data["con_records"]
    if not by_con:
        return "(No by_concept.csv data)"

    wcol = "active_weight_test"
    if wcol not in by_con[0]:
        wc = [c for c in by_con[0].keys() if c.startswith("active_weight_")]
        wcol = wc[0] if wc else None

    # Best match lookup
    best: Dict[str, str] = {}
    for rec in con_rec:
        rl = rec.get("ref_label", "") or ""
        items = rec.get("parsed_items") or []
        pri = {"Equivalent": 3, "Narrower": 2, "Broader": 1}
        b = None
        bs = -1
        for it in items:
            if not it.get("usable_as_schema"):
                continue
            sc = pri.get(it.get("judgement", ""), 0)
            if sc > bs:
                bs = sc
                b = it
        best[rl] = f"{b['trace_label']} ({b['judgement']})" if b else "—"

    rows = sorted(by_con, key=lambda r: safe_int(r.get(wcol, 0)), reverse=True)

    lines = [
        "=" * 100,
        f"  Table A2: Per-Concept — {ont_key}",
        "=" * 100,
        f"  {'REF Concept':<22s} {'w':>5s} {'Exact':>6s} {'Compat':>7s} {'Rank':>5s} {'Best Match':<30s}",
        "  " + "-" * 78,
    ]
    for r in rows:
        lbl = r.get("ref_label", "") or ""
        w = safe_int(r.get(wcol, 0))
        ce = "✓" if safe_int(r.get("covered_exact")) else "✗"
        cc = "✓" if safe_int(r.get("covered_compat")) else "✗"
        rk = r.get("first_rank_compat", "") or "—"
        bm = best.get(lbl, "—")
        if len(bm) > 30:
            bm = bm[:27] + "..."
        lines.append(f"  {lbl:<22s} {w:>5d} {ce:>6s} {cc:>7s} {rk:>5s} {bm:<30s}")

    lines.append("=" * 100)
    return "\n".join(lines)

# ================================================================
#  TABLE A3 — LLM Judge Statistics (per ontology, appendix)
# ================================================================
def make_table_a3(ont_key: str, data: dict) -> str:
    def stats(records: List[dict], kind: str) -> dict:
        jd = Counter()
        confs: List[float] = []
        pe = 0
        n = 0
        for rec in records:
            if (rec.get("parse_error") or "").strip():
                pe += 1
            for it in (rec.get("parsed_items") or []):
                n += 1
                jd[it.get("judgement", "?")] += 1
                c = safe_float(it.get("confidence"), default=None)
                if c is not None:
                    confs.append(float(c))
        confs.sort()
        nc = len(confs)
        return {
            "kind": kind,
            "n_anchors": len(records),
            "n_items": n,
            "parse_ok": f"{(1 - pe / max(len(records), 1)) * 100:.0f}%",
            "jd": dict(jd),
            "p50": f"{confs[nc // 2]:.2f}" if nc else "—",
            "p90": f"{confs[int(.9 * (nc - 1))]:.2f}" if nc >= 2 else "—",
        }

    rs = stats(data["rel_records"], "Relation")
    cs = stats(data["con_records"], "Concept")

    lines = ["=" * 70, f"  Table A3: LLM Judge Statistics — {ont_key}", "=" * 70]
    for s in [rs, cs]:
        lines.append(f"\n  {s['kind']}: {s['n_anchors']} anchors, {s['n_items']} judgements, parse={s['parse_ok']}")
        for j in ["Equivalent", "Narrower", "Broader", "Unrelated"]:
            c = s["jd"].get(j, 0)
            denom = max(s["n_items"], 1)
            lines.append(f"    {j:<14s}: {c:>4d} ({c/denom*100:.1f}%)")
        lines.append(f"    Confidence p50={s['p50']}  p90={s['p90']}")
    lines.append("=" * 70)
    return "\n".join(lines)

# ================================================================
#  TABLE X — Cross-Ontology Aggregate (THE main KDD table)
# ================================================================
def make_cross_ontology_table(all_data: Dict[str, dict]) -> str:
    keys = sorted(all_data.keys())

    W = 130
    lines = [
        "=" * W,
        "  Table X: Cross-Ontology Schema Alignment Summary (Test Split)",
        "=" * W,
        (f"  {'Ontology':<18s} {'#Rel':>5s} {'#Con':>5s}"
         f" {'RelCov%':>8s} {'RelExact%':>10s} {'RelMRR':>7s}"
         f" {'ConCov%':>8s} {'ConExact%':>10s} {'ConMRR':>7s}"
         f" {'DR%':>6s} {'RelPrec%':>9s} {'ConPrec%':>9s}"),
        "  " + "-" * (W - 4),
    ]

    agg: Dict[str, List[float]] = defaultdict(list)

    for k in keys:
        d = all_data[k]
        s = d["summary_by_split"].get("test", {})
        m = extract_metrics(s, d["by_rel"], d["by_con"])

        lines.append(
            f"  {k:<18s}"
            f" {m['n_active_rel']:>5d} {m['n_active_con']:>5d}"
            f" {fmt_pct(m['rel_cov_compat']):>8s} {fmt_pct(m['rel_cov_exact']):>10s} {fmt_dec(m['rel_mrr_k']):>7s}"
            f" {fmt_pct(m['con_cov_compat']):>8s} {fmt_pct(m['con_cov_exact']):>10s} {fmt_dec(m['con_mrr_k']):>7s}"
            f" {fmt_pct(m['dr_acc']):>6s} {fmt_pct(m['rel_prec_compat']):>9s} {fmt_pct(m['con_prec_compat']):>9s}"
        )

        for fld in ["rel_cov_compat", "rel_cov_exact", "rel_mrr_k",
                    "con_cov_compat", "con_cov_exact", "con_mrr_k",
                    "dr_acc", "rel_prec_compat", "con_prec_compat"]:
            agg[fld].append(float(m[fld] or 0.0))

    def avg(lst: List[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    lines.append("  " + "-" * (W - 4))
    lines.append(
        f"  {'MACRO AVG':<18s}"
        f" {'':>5s} {'':>5s}"
        f" {fmt_pct(avg(agg['rel_cov_compat'])):>8s} {fmt_pct(avg(agg['rel_cov_exact'])):>10s} {fmt_dec(avg(agg['rel_mrr_k'])):>7s}"
        f" {fmt_pct(avg(agg['con_cov_compat'])):>8s} {fmt_pct(avg(agg['con_cov_exact'])):>10s} {fmt_dec(avg(agg['con_mrr_k'])):>7s}"
        f" {fmt_pct(avg(agg['dr_acc'])):>6s} {fmt_pct(avg(agg['rel_prec_compat'])):>9s} {fmt_pct(avg(agg['con_prec_compat'])):>9s}"
    )

    lines.append("=" * W)
    lines.append("  #Rel/#Con = active REF relations/concepts in test.  Cov = Compat coverage.")
    lines.append("  Exact = Equivalent-only coverage.  MRR = Mean Reciprocal Rank @ top-K.")
    lines.append("  DR = Domain/Range accuracy (direction-relaxed).  Prec = Candidate precision.")
    lines.append("  All metrics weighted by gold-triple frequency.  GPT-5.1 judge.")
    return "\n".join(lines)

# ================================================================
#  LaTeX: Cross-Ontology Table (main paper table)
# ================================================================
def make_latex_cross_table(all_data: Dict[str, dict]) -> str:
    keys = sorted(all_data.keys())

    latex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Schema alignment across Text2KGBench ontologies (test split). "
        "Coverage reports the weighted fraction of reference schema elements recovered "
        "(Equivalent + valid Narrower). Direction-relaxed; GPT-5.1 LLM judge.}",
        "\\label{tab:cross-ontology}",
        "\\small",
        # 10 columns:
        # Ont | #Rel | #Con | RelCompat | RelExact | RelMRR | ConCompat | ConExact | ConMRR | DR
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{\\textbf{Active}} & \\multicolumn{2}{c}{\\textbf{Rel. Coverage}} & & \\multicolumn{2}{c}{\\textbf{Con. Coverage}} & & \\textbf{DR} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){7-8}",
        "\\textbf{Ontology} & \\textbf{\\#Rel} & \\textbf{\\#Con} & \\textbf{Compat} & \\textbf{Exact} & \\textbf{MRR} & \\textbf{Compat} & \\textbf{Exact} & \\textbf{MRR} & \\textbf{Acc.} \\\\",
        "\\midrule",
    ]

    agg: Dict[str, List[float]] = defaultdict(list)
    for k in keys:
        d = all_data[k]
        s = d["summary_by_split"].get("test", {})
        m = extract_metrics(s, d["by_rel"], d["by_con"])

        name = k.replace("_", "\\_")
        latex.append(
            f"{name} & {m['n_active_rel']} & {m['n_active_con']}"
            f" & {latex_pct(float(m['rel_cov_compat'] or 0.0))} & {latex_pct(float(m['rel_cov_exact'] or 0.0))} & {float(m['rel_mrr_k'] or 0.0):.3f}"
            f" & {latex_pct(float(m['con_cov_compat'] or 0.0))} & {latex_pct(float(m['con_cov_exact'] or 0.0))} & {float(m['con_mrr_k'] or 0.0):.3f}"
            f" & {latex_pct(float(m['dr_acc'] or 0.0))} \\\\"
        )
        for fld in ["rel_cov_compat", "rel_cov_exact", "rel_mrr_k",
                    "con_cov_compat", "con_cov_exact", "con_mrr_k", "dr_acc"]:
            agg[fld].append(float(m[fld] or 0.0))

    def avg(lst: List[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    latex.append("\\midrule")
    latex.append(
        f"\\textbf{{Macro Avg.}} & & "
        f" & {latex_pct(avg(agg['rel_cov_compat']))} & {latex_pct(avg(agg['rel_cov_exact']))} & {avg(agg['rel_mrr_k']):.3f}"
        f" & {latex_pct(avg(agg['con_cov_compat']))} & {latex_pct(avg(agg['con_cov_exact']))} & {avg(agg['con_mrr_k']):.3f}"
        f" & {latex_pct(avg(agg['dr_acc']))} \\\\"
    )

    latex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    return "\n".join(latex)

# ================================================================
#  FIGURES (requires matplotlib)
# ================================================================
TRACE_COLORS = ["#882255", "#44AA99", "#332288", "#E69F00", "#0072B2", "#CC6677"]

def generate_figures(all_data: Dict[str, dict], out_dir: Path) -> None:
    """Generate KDD-quality figures. Fails gracefully if matplotlib missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  [WARN] matplotlib not available — skipping figures.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(all_data.keys())
    n = len(keys)
    short_names = [k.split("_", 1)[1] if "_" in k else k for k in keys]

    # Gather test-split metrics
    ms = []
    for k in keys:
        d = all_data[k]
        s = d["summary_by_split"].get("test", {})
        ms.append(extract_metrics(s, d["by_rel"], d["by_con"]))

    # ─── Fig 1: Compat Coverage (grouped bar) ───
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(n)
    w = 0.35
    rel_vals = [float(m["rel_cov_compat"] or 0.0) * 100 for m in ms]
    con_vals = [float(m["con_cov_compat"] or 0.0) * 100 for m in ms]
    ax.bar(x - w/2, rel_vals, w, label="Relation Coverage", color=TRACE_COLORS[0])
    ax.bar(x + w/2, con_vals, w, label="Concept Coverage", color=TRACE_COLORS[1])
    ax.set_ylabel("Compat Coverage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=25, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    ax.set_title("Schema Coverage Across Ontologies (Test Split)")
    for i in range(n):
        ax.text(x[i] - w/2, rel_vals[i] + 1, f"{rel_vals[i]:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i] + w/2, con_vals[i] + 1, f"{con_vals[i]:.0f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_coverage_bar.pdf", dpi=300)
    fig.savefig(out_dir / "fig1_coverage_bar.png", dpi=300)
    plt.close(fig)
    print(f"  Fig 1 → {out_dir / 'fig1_coverage_bar.pdf'}")

    # ─── Fig 2: Stacked bar — Exact vs Narrower-only gap ───
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for idx, (title, ex_key, co_key) in enumerate([
        ("Relations", "rel_cov_exact", "rel_cov_compat"),
        ("Concepts",  "con_cov_exact", "con_cov_compat"),
    ]):
        ax = axes[idx]
        exact = [float(m[ex_key] or 0.0) * 100 for m in ms]
        nar   = [clamp_nonneg(float((m[co_key] or 0.0) - (m[ex_key] or 0.0))) * 100 for m in ms]
        ax.bar(x, exact, 0.6, label="Equivalent (Exact)", color=TRACE_COLORS[2])
        ax.bar(x, nar,   0.6, bottom=exact, label="Narrower (Subtype)", color=TRACE_COLORS[3])
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=25, ha="right")
        ax.set_ylabel("Coverage (%)" if idx == 0 else "")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Coverage Composition: Exact vs Subtype Refinement (Test)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_stacked_exact_narrower.pdf", dpi=300)
    fig.savefig(out_dir / "fig2_stacked_exact_narrower.png", dpi=300)
    plt.close(fig)
    print(f"  Fig 2 → {out_dir / 'fig2_stacked_exact_narrower.pdf'}")

    # ─── Fig 3: DR Accuracy vs Relation Coverage scatter ───
    fig, ax = plt.subplots(figsize=(6, 5))
    rel_cov = [float(m["rel_cov_compat"] or 0.0) * 100 for m in ms]
    dr_acc  = [float(m["dr_acc"] or 0.0) * 100 for m in ms]
    for i in range(n):
        ax.scatter(rel_cov[i], dr_acc[i], s=120, color=TRACE_COLORS[i % len(TRACE_COLORS)],
                   zorder=5, edgecolors="black", linewidth=0.5)
        ax.annotate(short_names[i], (rel_cov[i], dr_acc[i]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Relation Compat Coverage (%)")
    ax.set_ylabel("Domain/Range Accuracy (%)")
    ax.set_title("Coverage vs Domain/Range Accuracy (Test)")
    ax.set_xlim(max(0, min(rel_cov) - 10), 105)
    ax.set_ylim(max(0, min(dr_acc) - 10), 105)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_coverage_vs_dr.pdf", dpi=300)
    fig.savefig(out_dir / "fig3_coverage_vs_dr.png", dpi=300)
    plt.close(fig)
    print(f"  Fig 3 → {out_dir / 'fig3_coverage_vs_dr.pdf'}")

    # ─── Fig 4: Judgement Distribution (donut, aggregated) ───
    all_jd_rel = Counter()
    all_jd_con = Counter()
    for k in keys:
        for rec in all_data[k]["rel_records"]:
            for it in (rec.get("parsed_items") or []):
                all_jd_rel[it.get("judgement", "?")] += 1
        for rec in all_data[k]["con_records"]:
            for it in (rec.get("parsed_items") or []):
                all_jd_con[it.get("judgement", "?")] += 1

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    jd_order = ["Equivalent", "Narrower", "Broader", "Unrelated"]
    jd_colors = [TRACE_COLORS[2], TRACE_COLORS[3], TRACE_COLORS[1], "#BBBBBB"]

    for idx, (title, counter) in enumerate([
        ("Relation Judgements", all_jd_rel),
        ("Concept Judgements",  all_jd_con),
    ]):
        ax = axes[idx]
        vals = [counter.get(j, 0) for j in jd_order]
        total = sum(vals)
        if total == 0:
            ax.text(0.5, 0.5, "No judgements found", ha="center", va="center")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
            continue

        labels = [f"{j}\n{v} ({v/total*100:.0f}%)" for j, v in zip(jd_order, vals)]
        wedges, _ = ax.pie(vals, colors=jd_colors, startangle=90,
                           wedgeprops=dict(width=0.45, edgecolor="white"))
        ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(0.85, 0.5),
                  fontsize=8, frameon=False)
        ax.set_title(title, fontsize=10)

    fig.suptitle("LLM Judge Verdicts (Aggregated Across All Ontologies)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_judgement_donuts.pdf", dpi=300)
    fig.savefig(out_dir / "fig4_judgement_donuts.png", dpi=300)
    plt.close(fig)
    print(f"  Fig 4 → {out_dir / 'fig4_judgement_donuts.pdf'}")

    # ─── Fig 5: MRR@K comparison (horizontal bar) ───
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(n)
    h = 0.35
    rel_mrr = [float(m["rel_mrr_k"] or 0.0) for m in ms]
    con_mrr = [float(m["con_mrr_k"] or 0.0) for m in ms]
    ax.barh(y + h/2, rel_mrr, h, label="Relation MRR@K", color=TRACE_COLORS[0])
    ax.barh(y - h/2, con_mrr, h, label="Concept MRR@K", color=TRACE_COLORS[1])
    ax.set_yticks(y)
    ax.set_yticklabels(short_names)
    ax.set_xlabel("MRR@K")
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Mean Reciprocal Rank Across Ontologies (Test)")
    for i in range(n):
        ax.text(rel_mrr[i] + 0.01, y[i] + h/2, f"{rel_mrr[i]:.2f}", va="center", fontsize=7)
        ax.text(con_mrr[i] + 0.01, y[i] - h/2, f"{con_mrr[i]:.2f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_mrr_hbar.pdf", dpi=300)
    fig.savefig(out_dir / "fig5_mrr_hbar.png", dpi=300)
    plt.close(fig)
    print(f"  Fig 5 → {out_dir / 'fig5_mrr_hbar.pdf'}")

# ================================================================
#  MAIN DRIVER: generate_kdd_report (single ontology)
# ================================================================
def generate_kdd_report(eval_dir: Path, ont_key: str, write: bool = True) -> dict:
    """Generate all per-ontology tables. Returns the loaded data dict."""
    ed = Path(eval_dir).resolve()
    data = load_eval_data(ed)
    out = ed / "KDD_Tables"

    t1  = make_table1(ont_key, data)
    t2  = make_table2(ont_key, data)
    ta1 = make_table_a1(ont_key, data)
    ta2 = make_table_a2(ont_key, data)
    ta3 = make_table_a3(ont_key, data)

    print(f"\n{'='*60}")
    print(f"  KDD Report: {ont_key}")
    print(f"{'='*60}")
    print(t1)
    print()
    print(t2)

    if write:
        write_text(out / "Table1_Schema_Alignment.txt", t1)
        write_text(out / "Table2_Granularity.txt", t2)
        write_text(out / "TableA1_Per_Relation.txt", ta1)
        write_text(out / "TableA2_Per_Concept.txt", ta2)
        write_text(out / "TableA3_LLM_Judge.txt", ta3)

        # JSON bundle for programmatic access
        metrics = {}
        for sp, row in data["summary_by_split"].items():
            metrics[sp] = extract_metrics(row, data["by_rel"], data["by_con"])
        write_text(out / "all_metrics.json", json.dumps(
            {"ontology_key": ont_key, "metrics_by_split": metrics},
            ensure_ascii=False, indent=2
        ))

        print(f"  Files → {out}")

    return data

# ================================================================
#  MAIN DRIVER: generate_all_kdd_reports (multi-ontology)
# ================================================================
def generate_all_kdd_reports(
    ontologies: Dict[str, Path],
    cross_out_dir: Path,
    write: bool = True,
    make_figs: bool = True,
) -> None:
    """Run per-ontology reports + cross-ontology aggregate table + figures."""
    all_data: Dict[str, dict] = {}

    # Per-ontology
    for ont_key, eval_dir in sorted(ontologies.items()):
        data = generate_kdd_report(eval_dir, ont_key, write=write)
        all_data[ont_key] = data

    # Cross-ontology outputs
    cross_out = Path(cross_out_dir).resolve()
    cross_out.mkdir(parents=True, exist_ok=True)

    cross_txt = make_cross_ontology_table(all_data)
    cross_latex = make_latex_cross_table(all_data)

    print(f"\n{'='*60}")
    print("  Cross-Ontology Summary")
    print(f"{'='*60}")
    print(cross_txt)
    print()
    print(cross_latex)

    if write:
        write_text(cross_out / "TableX_Cross_Ontology.txt", cross_txt)
        write_text(cross_out / "TableX_Cross_Ontology_latex.tex", cross_latex)

        # Aggregate JSON
        agg = {}
        for k, d in all_data.items():
            s = d["summary_by_split"].get("test", {})
            agg[k] = extract_metrics(s, d["by_rel"], d["by_con"])
        write_text(cross_out / "cross_ontology_metrics.json",
                   json.dumps(agg, ensure_ascii=False, indent=2))

    if make_figs:
        print("\nGenerating figures...")
        generate_figures(all_data, cross_out / "figures")

    print(f"\n  All cross-ontology outputs → {cross_out}")


#endregion#?   KDD-Ready Post-SchemaEval Reporting (v6 — Fix notebook _i collision)
