"""TRACE <-> REF schema evaluation pipeline (LLM-as-judge, direction-relaxed).

Purpose:
    Evaluate a TRACE-KG induced schema against the Text2KGBench reference
    ontology using an LLM judge, with direction-relaxed relation matching.
    Produces per-relation / per-concept judgements and summary metrics
    (optionally precision-recall curves).

Inputs:
    - Anchored clusters + gold triples from build_gold_and_anchors.py.
    - A TRACE-KG run snapshot.

Outputs:
    - Per-ontology evaluation artifacts and summary.csv under the run's
      evaluation output directory.

External tools / datasets:
    - LLM backend: DSPy gateway from the tracekg package (tracekg.pipeline:
      TraceKGLLMConfig + make_lm_for_step), with an OpenAI fallback.
    - numpy and scikit-learn (optional, for PR/AP metrics).
    - Default judge model gpt-5.1.
"""
#region:#?     # TRACE ↔ REF Schema Evaluation Pipeline (KDD-ready, direction-relaxed)


# ============================================================
# TRACE ↔ REF Schema Evaluation Pipeline (KDD-ready, direction-relaxed)
# - Uses AnchoredClusters (REF anchor + top TRACE candidates)
# - Uses gold_triples.jsonl ONLY to define ACTIVE anchors + weights per split
# - Uses LLM as judge (per-anchor, top-K candidates in one prompt)
# - Produces: summary.csv, by_relation.csv, by_concept.csv, llm_*_records.jsonl, audit_subset_*.jsonl
#
# Notebook-friendly (no argparse needed).
# ============================================================

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter, defaultdict

# Optional metrics (AP/PR)
try:
    import numpy as np
except Exception:
    np = None

try:
    from sklearn.metrics import precision_recall_curve, average_precision_score
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False


# -----------------------------
# IO helpers
# -----------------------------
def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")

def read_json(p: Path) -> Any:
    return json.loads(read_text(p))

def read_jsonl(p: Path) -> List[dict]:
    out = []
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
                continue
    return out

def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def write_jsonl(p: Path, rows: List[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def write_csv(p: Path, rows: List[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    cols = sorted({k for r in rows for k in r.keys()})
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


# -----------------------------
# Basic normalization
# -----------------------------
def clean_label(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s

def infer_split_from_id(sentence_id: str) -> str:
    s = (sentence_id or "").lower()
    if re.search(r"(^|_)train(_|$)", s): return "train"
    if re.search(r"(^|_)valid(_|$)|(^|_)dev(_|$)|(^|_)val(_|$)", s): return "valid"
    if re.search(r"(^|_)test(_|$)", s): return "test"
    return "all"

def resolve_ontology_key(data_root: Path, ontology_num_or_key: str | int) -> str:
    """
    19 -> finds '19_film_ontology.json' and returns '19_film'
    '19_film' -> returns it (after checking it exists).
    """
    data_root = Path(data_root).resolve()
    ont_dir = data_root / "dbpedia-webnlg" / "Raw" / "ontologies"
    x = str(ontology_num_or_key).strip()

    if "_" in x and x.split("_")[0].isdigit():
        key = x
        ont_path = ont_dir / f"{key}_ontology.json"
        if not ont_path.exists():
            raise FileNotFoundError(f"Ontology not found: {ont_path}")
        return key

    if not x.isdigit():
        raise ValueError(f"ontology_num_or_key must be int or like '19_film'. Got: {ontology_num_or_key}")

    num = int(x)
    hits = sorted(ont_dir.glob(f"{num}_*_ontology.json"))
    if not hits:
        raise FileNotFoundError(f"No ontology file found for {num} in {ont_dir}")
    hits = sorted(hits, key=lambda p: len(p.stem))
    key = hits[0].stem.replace("_ontology", "")
    return key


# ============================================================
# Load REF ontology + gold triples
# ============================================================
@dataclass
class RefRelation:
    label: str
    domain: str
    range: str

def load_ref_ontology(ref_path: Path) -> Tuple[List[str], List[RefRelation]]:
    data = read_json(ref_path)
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    relations = data.get("relations", []) if isinstance(data, dict) else []

    ref_concepts = []
    for c in concepts:
        lbl = clean_label(c.get("label") or c.get("qid") or "")
        if lbl:
            ref_concepts.append(lbl)
    ref_concepts = list(dict.fromkeys(ref_concepts))

    ref_rels = []
    seen = set()
    for r in relations:
        lbl = clean_label(r.get("label") or r.get("pid") or "")
        if not lbl or lbl in seen:
            continue
        seen.add(lbl)
        dom = clean_label(r.get("domain") or "")
        rng = clean_label(r.get("range") or "")
        ref_rels.append(RefRelation(label=lbl, domain=dom, range=rng))

    return ref_concepts, ref_rels

def load_gold_triples(path: Path) -> List[dict]:
    """
    Expects one-triple-per-row records like:
      {split, sentence_id, sent?, subject, predicate, object}
    Returns:
      [{split, sentence_id, sub, pred, obj}]
    """
    rows = read_jsonl(path)
    out = []
    for r in rows:
        sid = clean_label(r.get("sentence_id") or r.get("id") or "")
        sp  = clean_label(r.get("split") or "") or infer_split_from_id(sid)
        sub = clean_label(r.get("subject") or r.get("sub") or "")
        pred = clean_label(r.get("predicate") or r.get("pred") or r.get("rel") or "")
        obj = clean_label(r.get("object") or r.get("obj") or "")
        if pred and (sub or obj):
            out.append({"split": sp, "sentence_id": sid, "sub": sub, "pred": pred, "obj": obj})
    return out

def compute_active_sets(ref_rels: List[RefRelation], gold: List[dict]) -> Dict[str, dict]:
    """
    Per split:
      active_pred_freq: counts of predicates in REF and appearing in gold split
      active_concept_weight: induced from domain/range of active predicates (weighted by freq)
    """
    pred2dr = {r.label: (r.domain, r.range) for r in ref_rels}
    ref_pred_set = set(pred2dr.keys())

    by_split = defaultdict(list)
    for t in gold:
        by_split[t["split"]].append(t)
        by_split["all"].append(t)

    out = {}
    for sp, triples in by_split.items():
        all_pred = Counter([x["pred"] for x in triples if x.get("pred")])
        active_pred = Counter({p: c for p, c in all_pred.items() if p in ref_pred_set})

        concept_w = Counter()
        for p, c in active_pred.items():
            d, r = pred2dr.get(p, ("", ""))
            if d:
                concept_w[d] += c
            if r:
                concept_w[r] += c

        out[sp] = {
            "all_pred_freq": dict(all_pred),
            "active_pred_freq": dict(active_pred),
            "active_concept_weight": dict(concept_w),
        }
    return out


# ============================================================
# Load anchored clusters (REF anchors + TRACE members)
# ============================================================
def load_anchored_clusters(path: Path) -> Tuple[Dict[str, dict], dict]:
    data = read_json(path)
    global_cfg = data.get("_global", {}) if isinstance(data, dict) else {}
    clusters = {k: v for k, v in data.items() if k != "_global"} if isinstance(data, dict) else {}
    return clusters, global_cfg

def ref_key_to_label(ref_key: str) -> str:
    # "REF::relation::releaseDate" -> "releaseDate"
    parts = (ref_key or "").split("::")
    return parts[-1] if parts else ref_key

def get_topk_members(cluster_block: dict, k: int) -> List[dict]:
    members = cluster_block.get("members", []) or []
    def sim(m):
        try:
            return float(m.get("anchor_sim") or 0.0)
        except Exception:
            return 0.0
    return sorted(members, key=sim, reverse=True)[:max(0, int(k))]


# ============================================================
# LLM backends (DSPy preferred; OpenAI fallback)
# ============================================================
class LLMBackend:
    def complete(self, system: str, user: str, max_tokens: int) -> str:
        raise NotImplementedError

class DSPyBackend(LLMBackend):
    """
    Uses your TRACE KG DSPy gateway from tracekg.pipeline:
      TraceKGLLMConfig + make_lm_for_step
    """
    def __init__(self, model: str, max_tokens: int, step: str = "rel_res", tkg_module_name: str = "tracekg.pipeline"):
        import importlib
        self.tkg = importlib.import_module(tkg_module_name)
        self.cfg = self.tkg.TraceKGLLMConfig(default_model=model, max_tokens=max_tokens, temperature=None)
        self.lm = self.tkg.make_lm_for_step(self.cfg, step)

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        prompt = f"{system}\n\n{user}"
        try:
            out = self.lm(prompt)
        except Exception as e:
            return f'{{"error":"DSPy LM call failed: {str(e)}"}}'
        if isinstance(out, list):
            return str(out[0] if out else "")
        return str(out or "")


import json, re
from typing import Optional

def repair_and_extract_json(text: str) -> Optional[dict]:
    """
    Try to extract a JSON object/array from noisy LLM text and repair common issues.
    Returns Python object (dict/list) or None.
    """
    if not text:
        return None
    # 1) remove code fences
    text = re.sub(r"```(?:json)?\n", "", text)
    text = re.sub(r"```\n?$", "", text)
    text = text.strip()

    # 2) try quick find of first balanced {...} or [...]
    def find_balanced(s, open_ch='{', close_ch='}'):
        start = s.find(open_ch)
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            if s[i] == open_ch:
                depth += 1
            elif s[i] == close_ch:
                depth -= 1
                if depth == 0:
                    return s[start:i+1]
        return None

    body = find_balanced(text, '{', '}') or find_balanced(text, '[', ']') or text

    # 3) common repairs
    cand = body

    # replace single quotes with double quotes when safe (naive)
    # but avoid converting in numeric/existing proper JSON—we do a conservative replace:
    cand = cand.replace("\n", " ")

    # Replace Python booleans/None -> JSON
    cand = re.sub(r"\bNone\b", "null", cand)
    cand = re.sub(r"\bTrue\b", "true", cand)
    cand = re.sub(r"\bFalse\b", "false", cand)

    # Replace fancy quotes
    cand = cand.replace("’", "'").replace("“", '"').replace("”", '"')

    # Remove trailing commas before } or ]
    cand = re.sub(r",\s*(}]|\])", r"\1", cand)
    cand = re.sub(r",\s*([}\]])", r"\1", cand)

    # If we still have single quotes around keys/strings, convert them to double quotes
    # Only do this if there are no double quotes already (best-effort)
    if '"' not in cand and ("'" in cand):
        cand = cand.replace("'", '"')

    # Try json.loads
    try:
        return json.loads(cand)
    except Exception:
        # last resort: try to extract key:value pairs and wrap into object (dangerous — skip)
        return None


from openai import OpenAI
import json

class OpenAIBackend(LLMBackend):
    def __init__(self, model: str):
        self.client = OpenAI()
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            return json.dumps({"error": f"OpenAI call failed: {str(e)}"})
        
        

def make_backend(use_llm: bool, prefer_dspy: bool, model: str, max_tokens: int, step: str) -> LLMBackend:
    if not use_llm:
        raise RuntimeError("use_llm=False, but SchemaEval requires an LLM backend.")

    # Try DSPy first (if requested)
    if prefer_dspy:
        try:
            return DSPyBackend(model=model, max_tokens=max_tokens, step=step)
        except Exception as e:
            print(f"[WARN] DSPyBackend init failed for step='{step}'. Falling back to OpenAIBackend.")
            print(f"[WARN] DSPy error: {e}")

    # Fallback: OpenAI
    try:
        return OpenAIBackend(model=model)
    except Exception as e:
        raise RuntimeError(f"[FATAL] Could not initialize any LLM backend. OpenAIBackend failed: {e}")
    
    
# ============================================================
# LLM prompting + robust JSON extraction
# ============================================================
JUDGEMENTS = ["Equivalent", "Narrower", "Broader", "Unrelated"]

def _hash_prompt(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]

def _extract_json_obj(text: str) -> dict:
    s = (text or "").strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {"error": "no_json_object_found", "raw": s[:1600]}
    blob = m.group(0)
    blob = re.sub(r",\s*([\]}])", r"\1", blob)
    try:
        return json.loads(blob)
    except Exception as e:
        return {"error": f"json_parse_failed: {str(e)}", "raw": blob[:1600]}

def build_relation_prompt(anchor: dict, candidates: List[dict]) -> str:
    """
    Direction-relaxed judging.
    """
    label = clean_label(anchor.get("label", ""))
    meta = anchor.get("meta", {}) or {}
    dom = clean_label(meta.get("domain", ""))
    rng = clean_label(meta.get("range", ""))
    gold_examples = anchor.get("members") or anchor.get("evidence") or ""

    lines = []
    lines.append(f"REF relation (anchor): {label}")
    if dom or rng:
        lines.append(f"REF domain: {dom}")
        lines.append(f"REF range: {rng}")
    if gold_examples:
        lines.append(f"Gold examples (sample): {str(gold_examples)[:700]}")

    lines.append("\nTRACE candidates (ranked by similarity):")
    for i, c in enumerate(candidates, 1):
        meta_c = c.get("meta", {}) or {}
        lines.append(f"\n[{i}] trace_label: {clean_label(c.get('label',''))}")
        lines.append(f"    anchor_sim: {c.get('anchor_sim',0)}")
        lines.append(f"    type_hint: {str(c.get('type_hint',''))[:180]}")
        lines.append(f"    desc: {str(c.get('desc',''))[:420]}")
        lines.append(f"    evidence: {str(c.get('evidence',''))[:420]}")
        lines.append(f"    trace_domain_classes: {meta_c.get('domain_classes', [])}")
        lines.append(f"    trace_range_classes: {meta_c.get('range_classes', [])}")

    lines.append(
        """
Task:
For EACH TRACE candidate, classify its semantic relation to the REF relation:

IMPORTANT: Direction is RELAXED.
- If the TRACE relation is the inverse of the REF relation (writer_of vs writer), do NOT mark it Unrelated.
  Judge it by meaning (Equivalent/Narrower/Broader), and mention direction in 'remark' if relevant.

Judgement meanings:
- Equivalent: same meaning (direction may be same or inverse).
- Narrower: valid refinement/special-case of the REF meaning.
- Broader: more general than REF.
- Unrelated: not corresponding.

Fields:
- usable_as_schema: true if this TRACE relation can be used to cover the REF relation meaning in schema evaluation (direction-relaxed).
- confidence: 0..1
- justification: one sentence
- remark: any extra note (e.g., inverse direction, missing constraints, etc.)

Return STRICT JSON ONLY:
{
  "ref_label": "<REF relation>",
  "ref_kind": "relation",
  "items": [
    {
      "trace_label": "...",
      "judgement": "Equivalent|Narrower|Broader|Unrelated",
      "usable_as_schema": true/false,
      "confidence": 0.0,
      "justification": "...",
      "remark": "..."
    }
  ]
}
""".strip()
    )
    return "\n".join(lines)

def build_concept_prompt(anchor: dict, candidates: List[dict]) -> str:
    label = clean_label(anchor.get("label", ""))
    gold_instances = anchor.get("members") or anchor.get("evidence") or ""
    desc = anchor.get("desc") or ""

    lines = []
    lines.append(f"REF concept (anchor): {label}")
    if desc:
        lines.append(f"REF context: {str(desc)[:800]}")
    if gold_instances:
        lines.append(f"Gold instances (sample): {str(gold_instances)[:700]}")

    lines.append("\nTRACE candidates (ranked by similarity):")
    for i, c in enumerate(candidates, 1):
        meta_c = c.get("meta", {}) or {}
        lines.append(f"\n[{i}] trace_label: {clean_label(c.get('label',''))}")
        lines.append(f"    anchor_sim: {c.get('anchor_sim',0)}")
        lines.append(f"    type_hint: {str(c.get('type_hint',''))[:180]}")
        lines.append(f"    desc: {str(c.get('desc',''))[:420]}")
        lines.append(f"    evidence: {str(c.get('evidence',''))[:420]}")
        lines.append(f"    members: {str(c.get('members',''))[:240]}")
        lines.append(f"    trace_meta: class_group={meta_c.get('class_group','')}, class_type_hint={meta_c.get('class_type_hint','')}")


    lines.append(
        """
Task:
For EACH TRACE candidate, classify its semantic relation to the REF concept:

- Equivalent: same concept/type (possibly with a different name).
- Narrower: valid subtype/refinement of REF (e.g., Actor is Narrower than Person).
- Broader: supertype/generalization (e.g., Agent is Broader than Person).
- Unrelated: not corresponding at all.

Fields:
- usable_as_schema: IMPORTANT — set this to true if the TRACE concept meaningfully
  covers or partially covers the REF concept in a schema evaluation context.
  Specifically:
    * Equivalent → ALWAYS usable_as_schema = true
    * Narrower → usable_as_schema = true IF the TRACE concept covers a significant
      portion of the REF concept's instances in this domain. A subtype that captures
      the dominant or primary subset of the REF concept IS usable. Only set false if
      the subtype is extremely niche and covers a negligible fraction.
    * Broader → usable_as_schema = true IF the broader concept is still informative
      and not excessively generic (e.g., "Thing" or "Entity" would be false).
    * Unrelated → ALWAYS usable_as_schema = false
- confidence: 0..1
- justification: one sentence
- remark: any extra note (e.g., coverage extent, what is missed)

Return STRICT JSON ONLY:
{
  "ref_label": "<REF concept>",
  "ref_kind": "concept",
  "items": [
    {
      "trace_label": "...",
      "judgement": "Equivalent|Narrower|Broader|Unrelated",
      "usable_as_schema": true/false,
      "confidence": 0.0,
      "justification": "...",
      "remark": "..."
    }
  ]
}
""".strip()
    )
    return "\n".join(lines)

def normalize_llm_items(obj: dict, fallback_ref_label: str) -> List[dict]:
    items = obj.get("items", []) if isinstance(obj, dict) else []
    out = []
    for it in items:
        tl = clean_label(it.get("trace_label") or "")
        jd = clean_label(it.get("judgement") or "")
        ua = bool(it.get("usable_as_schema")) if "usable_as_schema" in it else False
        try:
            cf = float(it.get("confidence") or 0.0)
        except Exception:
            cf = 0.0
        justification = clean_label(it.get("justification") or it.get("note") or "")
        remark = clean_label(it.get("remark") or "")

        if not tl:
            continue
        if jd not in JUDGEMENTS:
            jd = "Unrelated"

        out.append({
            "ref_label": clean_label(obj.get("ref_label") or fallback_ref_label),
            "trace_label": tl,
            "judgement": jd,
            "usable_as_schema": ua,
            "confidence": cf,
            "justification": justification,
            "remark": remark,
        })
    return out


# ============================================================
# Judging anchors with caching (1 prompt per anchor)
# ============================================================
@dataclass
class LLMConfig:
    use_llm: bool = True
    prefer_dspy: bool = True
    model: str = "gpt-5.1"
    max_tokens: int = 1400
    top_k: int = 6
    reuse_cached: bool = True
    # Judge inactive anchors too? (usually False to save cost)
    judge_inactive_anchors: bool = False

@dataclass
class EvalConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    # Which splits to report
    report_splits: Tuple[str, ...] = ("test", "all")
    # Similarity calibration (AP/PR)
    compute_pr_curve: bool = True
    # Audit subset size
    audit_n: int = 12

def load_llm_cache(path: Path) -> Dict[Tuple[str,str,str], dict]:
    """
    key = (kind, ref_label, prompt_hash)
    """
    cache = {}
    if not path.exists():
        return cache
    for r in read_jsonl(path):
        k = (clean_label(r.get("kind")), clean_label(r.get("ref_label")), clean_label(r.get("prompt_hash")))
        if all(k):
            cache[k] = r
    return cache

def judge_kind(
    *,
    kind: str,  # "relation" or "concept"
    clusters: Dict[str, dict],
    active_weight_union: Dict[str, int],
    backend: Optional[LLMBackend],
    cfg: EvalConfig,
    out_records_jsonl: Path,
) -> Tuple[List[dict], Dict[str, dict]]:
    """
    Returns:
      flat_items: one row per (anchor,candidate) judgement
      per_anchor: anchor stats including ranks and coverage flags
    """
    out_records_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cache = load_llm_cache(out_records_jsonl) if cfg.llm.reuse_cached else {}

    system = "You are a precise ontology alignment judge. Return strict JSON only. No markdown."

    flat_items: List[dict] = []
    per_anchor: Dict[str, dict] = {}
    records_to_write: List[dict] = []

    for ref_key, blk in clusters.items():
        ref_label = ref_key_to_label(ref_key)
        w_union = int(active_weight_union.get(ref_label, 0))

        if (not cfg.llm.judge_inactive_anchors) and (w_union <= 0):
            continue

        anchor = blk.get("anchor", {}) or {}
        cands = get_topk_members(blk, cfg.llm.top_k)

        # build prompt + hash
        if kind == "relation":
            prompt = build_relation_prompt(anchor, cands)
        else:
            prompt = build_concept_prompt(anchor, cands)
        ph = _hash_prompt(prompt)

        cache_key = (kind, ref_label, ph)
        if cfg.llm.reuse_cached and cache_key in cache:
            rec = cache[cache_key]
            items_norm = rec.get("parsed_items", []) or []
        else:
            if backend is None:
                raw = json.dumps({"error": "NO_BACKEND_INITIALIZED", "ref_label": ref_label, "ref_kind": kind, "items": []})
                obj = _extract_json_obj(raw)
            else:
                raw = backend.complete(system=system, user=prompt, max_tokens=cfg.llm.max_tokens)
                obj = _extract_json_obj(raw)

            items_norm = normalize_llm_items(obj, ref_label)
            rec = {
                "kind": kind,
                "ref_label": ref_label,
                "llm_model": cfg.llm.model,
                "top_k": cfg.llm.top_k,
                "timestamp": time.time(),
                "prompt_hash": ph,
                "prompt": prompt,
                "raw": raw,
                "parse_error": clean_label(obj.get("error") or ""),
                "parsed_items": items_norm,
                # snapshot candidates (for audit/debug)
                "candidates": [
                    {"trace_label": clean_label(c.get("label","")), "anchor_sim": float(c.get("anchor_sim") or 0.0)}
                    for c in cands
                ],
            }

        records_to_write.append(rec)

        # ranks: candidate order is the cands list order
        rank_map = {clean_label(c.get("label","")): (i+1) for i, c in enumerate(cands)}

        # helper flags
        def usable(it): return bool(it.get("usable_as_schema"))
        def eq(it): return (it["judgement"] == "Equivalent") and usable(it)
        def compat(it): return (it["judgement"] in ("Equivalent","Narrower")) and usable(it)
        def gen(it): return (it["judgement"] in ("Equivalent","Narrower","Broader")) and usable(it)
        def narrower(it): return (it["judgement"] == "Narrower") and usable(it)

        items_for_anchor = [it for it in (items_norm or []) if it.get("ref_label") == ref_label]

        eq_items = [it for it in items_for_anchor if eq(it)]
        compat_items = [it for it in items_for_anchor if compat(it)]
        gen_items = [it for it in items_for_anchor if gen(it)]
        narrower_items = [it for it in items_for_anchor if narrower(it)]

        def first_rank(items_list):
            ranks = []
            for it in items_list:
                r = rank_map.get(it["trace_label"], None)
                if r is not None:
                    ranks.append(r)
            return min(ranks) if ranks else None

        r_eq = first_rank(eq_items)
        r_comp = first_rank(compat_items)
        r_gen = first_rank(gen_items)

        per_anchor[ref_label] = {
            "ref_label": ref_label,
            "n_candidates_present": len(blk.get("members", []) or []),
            "n_judged": len(items_for_anchor),
            "n_equivalent_usable": len(eq_items),
            "n_compat_usable": len(compat_items),
            "n_gen_usable": len(gen_items),
            "n_narrower_usable": len(narrower_items),

            "covered_exact": int(r_eq is not None),
            "covered_compat": int(r_comp is not None),
            "covered_gen": int(r_gen is not None),

            "first_rank_exact": r_eq or "",
            "first_rank_compat": r_comp or "",
            "first_rank_gen": r_gen or "",
        }

        # attach flat rows (for calibration + debugging)
        for it in items_for_anchor:
            it2 = dict(it)
            it2["kind"] = kind
            it2["anchor_weight_union"] = w_union
            it2["anchor_candidate_rank"] = rank_map.get(it["trace_label"], "")
            it2["anchor_sim"] = next((c.get("anchor_sim") for c in cands if clean_label(c.get("label","")) == it["trace_label"]), "")
            flat_items.append(it2)

    write_jsonl(out_records_jsonl, records_to_write)
    return flat_items, per_anchor


# ============================================================
# Metrics (weighted, threshold-free)
# ============================================================
def weighted_mean(vals: List[float], wts: List[float]) -> float:
    denom = float(sum(wts)) if wts else 0.0
    if denom <= 0:
        return 0.0
    return float(sum(v*w for v, w in zip(vals, wts)) / denom)

def compute_weighted_coverage(per_anchor: Dict[str, dict], weights: Dict[str,int], mode: str) -> float:
    """
    mode in {"exact","compat","gen"}
    """
    col = {"exact":"covered_exact","compat":"covered_compat","gen":"covered_gen"}[mode]
    anchors = [(a,w) for a,w in weights.items() if w > 0]
    if not anchors:
        return 0.0
    vals=[]; wts=[]
    for a,w in anchors:
        vals.append(float(per_anchor.get(a, {}).get(col, 0)))
        wts.append(float(w))
    return weighted_mean(vals, wts)

def compute_rank_metrics(per_anchor: Dict[str, dict], weights: Dict[str,int], k: int, mode: str) -> Dict[str,float]:
    """
    mode in {"exact","compat","gen"}
    """
    rank_col = {"exact":"first_rank_exact","compat":"first_rank_compat","gen":"first_rank_gen"}[mode]
    anchors = [(a,w) for a,w in weights.items() if w > 0]
    if not anchors:
        return {"hits_at_k":0.0, "mrr_at_k":0.0}
    hit=[]; mrr=[]; wts=[]
    for a,w in anchors:
        r = per_anchor.get(a, {}).get(rank_col, "")
        try:
            r = int(r) if r != "" else None
        except Exception:
            r = None
        hit.append(1.0 if (r is not None and r <= k) else 0.0)
        mrr.append((1.0 / r) if (r is not None and r <= k and r > 0) else 0.0)
        wts.append(float(w))
    return {"hits_at_k": weighted_mean(hit, wts), "mrr_at_k": weighted_mean(mrr, wts)}

def compute_candidate_precision(flat_items: List[dict], weights: Dict[str,int], allow_judgements: Tuple[str,...]) -> Optional[float]:
    """
    Candidate precision among judged candidates for ACTIVE anchors:
      valid = usable_as_schema AND judgement in allow_judgements
    """
    active_refs = {r for r,w in weights.items() if w > 0}
    pool = [x for x in flat_items if x.get("ref_label") in active_refs]
    if not pool:
        return None
    good = [x for x in pool if bool(x.get("usable_as_schema")) and x.get("judgement") in allow_judgements]
    return float(len(good) / len(pool))

def compute_refinement_rate(per_anchor: Dict[str, dict], weights: Dict[str,int]) -> float:
    """
    RefinementRate (weighted):
      anchors where covered_compat=1 but covered_exact=0 (i.e., only Narrower provides compatibility)
    """
    anchors = [(a,w) for a,w in weights.items() if w > 0]
    if not anchors:
        return 0.0
    vals=[]; wts=[]
    for a,w in anchors:
        rec = per_anchor.get(a, {})
        only_refined = (int(rec.get("covered_compat",0)) == 1) and (int(rec.get("covered_exact",0)) == 0)
        vals.append(1.0 if only_refined else 0.0)
        wts.append(float(w))
    return weighted_mean(vals, wts)

def compute_similarity_ap(flat_items: List[dict], weights: Dict[str,int], allow_judgements: Tuple[str,...], out_csv: Optional[Path]=None, kind: str="") -> Dict[str,Any]:
    if not SKLEARN_OK:
        return {"ap": None, "n": 0, "note":"sklearn_not_available"}
    active_refs = {r for r,w in weights.items() if w > 0}
    pool = [x for x in flat_items if x.get("ref_label") in active_refs]
    if not pool:
        return {"ap": None, "n": 0, "note":"no_pairs"}

    y_true=[]
    y_score=[]
    for x in pool:
        try:
            s = float(x.get("anchor_sim") or 0.0)
        except Exception:
            s = 0.0
        good = bool(x.get("usable_as_schema")) and (x.get("judgement") in allow_judgements)
        y_true.append(1 if good else 0)
        y_score.append(s)

    if not any(y_true):
        return {"ap": None, "n": len(y_true), "note":"no_positive_labels"}

    ap = float(average_precision_score(y_true, y_score))
    prec, rec, thr = precision_recall_curve(y_true, y_score)

    if out_csv is not None:
        rows=[]
        for i in range(len(thr)):
            rows.append({"kind": kind, "threshold": float(thr[i]), "precision": float(prec[i]), "recall": float(rec[i])})
        rows.append({"kind": kind, "threshold": "", "precision": float(prec[-1]), "recall": float(rec[-1])})
        write_csv(out_csv, rows)

    return {"ap": ap, "n": len(y_true), "note": ""}


# ============================================================
# Domain/Range consistency (direction-relaxed)
# ============================================================


def build_llm_valid_concept_map(flat_concept_items: List[dict]) -> Dict[str, str]:
    """
    TRACE class label -> REF concept label
    (prefer Equivalent over Narrower; then higher confidence)
    """
    priority = {"Equivalent": 2, "Narrower": 1, "Broader": 0, "Unrelated": 0}
    best: Dict[str, Tuple[Tuple[int,float], str]] = {}
    for it in flat_concept_items:
        tl = clean_label(it.get("trace_label"))
        ref = clean_label(it.get("ref_label"))
        jd = clean_label(it.get("judgement"))
        ua = bool(it.get("usable_as_schema"))
        if not tl or not ref:
            continue
        if (not ua) or (jd not in ("Equivalent","Narrower","Broader")):
            continue
        score = (priority.get(jd,0), float(it.get("confidence") or 0.0))
        if (tl not in best) or (score > best[tl][0]):
            best[tl] = (score, ref)
    return {tl: ref for tl, (_, ref) in best.items()}


def build_auto_concept_map_from_clusters(ent_clusters: Dict[str, dict]) -> Dict[str, str]:
    """
    Deterministic map TRACE class label -> assigned REF concept anchor label.
    """
    m={}
    for ref_key, blk in ent_clusters.items():
        ref_label = ref_key_to_label(ref_key)
        for it in blk.get("members", []) or []:
            tl = clean_label(it.get("label"))
            if tl:
                m[tl] = ref_label
    return m


    
    
    
def domain_range_accuracy_direction_relaxed(
    *,
    ref_rels: List[RefRelation],
    rel_clusters: Dict[str, dict],
    rel_per_anchor: Dict[str, dict],
    rel_flat_items: List[dict],
    concept_map_llm: Dict[str, str],
    concept_map_auto: Dict[str, str],
    active_pred_freq: Dict[str, int],
    top_k: int,
    use_mode: str = "compat",
    # NEW: pass ref_concepts and all entity LLM flat items for richer matching
    ref_concepts: Optional[List[str]] = None,
    ent_flat_items: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """
    Direction-relaxed domain/range accuracy with multi-strategy concept resolution.

    Strategy for mapping a TRACE class label to a REF concept:
      1. LLM concept map (highest priority — from judged concept alignments)
      2. Literal/primitive type equivalence table
      3. Substring/case-insensitive match against REF concept labels
      4. Auto concept map from cluster assignment (lowest priority)
    """
    pred2dr = {r.label: (r.domain, r.range) for r in ref_rels}

    # Build the set of REF concept labels for fuzzy matching
    ref_concept_set = set(ref_concepts or [])
    ref_concept_lower = {c.lower(): c for c in ref_concept_set}

    # Literal type equivalences: TRACE label patterns -> REF type labels
    LITERAL_EQUIV: Dict[str, List[str]] = {
        "number": ["Monetary amount", "Film runtime", "Calendar year", "Career milestone",
                    "Budget", "Revenue", "Gross", "Runtime"],
        "string": ["Language code", "External database identifier", "Language coding standard"],
        "Year":   ["Calendar year", "Career milestone"],
        "Date":   ["Calendar date", "Calendar year"],
    }
    # Build reverse map: TRACE label -> set of REF literal types it can match
    trace_to_literal_ref: Dict[str, set] = defaultdict(set)
    for ref_type, trace_labels in LITERAL_EQUIV.items():
        for tl in trace_labels:
            trace_to_literal_ref[tl].add(ref_type)
            trace_to_literal_ref[tl.lower()].add(ref_type)

    # Also build: for each TRACE label that was judged as usable for some REF concept,
    # collect ALL (ref_concept, judgement, confidence) pairs
    trace_to_all_refs: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
    if ent_flat_items:
        for it in (ent_flat_items or []):
            tl = clean_label(it.get("trace_label"))
            ref = clean_label(it.get("ref_label"))
            jd = clean_label(it.get("judgement"))
            ua = bool(it.get("usable_as_schema"))
            cf = float(it.get("confidence") or 0.0)
            if tl and ref and ua and jd in ("Equivalent", "Narrower", "Broader"):
                trace_to_all_refs[tl].append((ref, jd, cf))

    def map_one_trace_class(trace_cls: str, target_ref: str) -> bool:
        """Check if trace_cls can map to target_ref through any strategy."""
        tc = clean_label(trace_cls)
        tr = clean_label(target_ref)
        if not tc or not tr:
            return False

        # Strategy 1: LLM concept map (direct)
        llm_mapped = concept_map_llm.get(tc)
        if llm_mapped and llm_mapped == tr:
            return True

        # Strategy 1b: Check ALL LLM judgements (not just best one)
        for (ref, jd, cf) in trace_to_all_refs.get(tc, []):
            if ref == tr:
                return True

        # Strategy 2: Literal type equivalence
        if tr.lower() in ("number", "string", "year", "date"):
            if tc in trace_to_literal_ref and tr in trace_to_literal_ref[tc]:
                return True
            if tc.lower() in trace_to_literal_ref and tr in trace_to_literal_ref[tc.lower()]:
                return True

        # Strategy 3: Case-insensitive exact match
        if tc.lower() == tr.lower():
            return True

        # Strategy 3b: Substring containment (e.g., "Film director" contains "Film")
        # Only match if target_ref appears as a word in trace_cls or vice versa
        tc_words = set(tc.lower().split())
        tr_words = set(tr.lower().split())
        if tr_words and tr_words.issubset(tc_words):
            return True

        # Strategy 3c: Match known REF concept via lower-case lookup
        if tc.lower() in ref_concept_lower and ref_concept_lower[tc.lower()] == tr:
            return True

        # Strategy 4: Auto concept map (lowest priority)
        auto_mapped = concept_map_auto.get(tc)
        if auto_mapped and auto_mapped == tr:
            return True

        return False

    # Build judgement lookup
    by_ref = defaultdict(dict)
    for it in rel_flat_items:
        ref = clean_label(it.get("ref_label"))
        tl = clean_label(it.get("trace_label"))
        if ref and tl:
            by_ref[ref][tl] = (clean_label(it.get("judgement")), bool(it.get("usable_as_schema")))

    def ok_j(jd: str) -> bool:
        if use_mode == "exact":
            return jd == "Equivalent"
        if use_mode == "compat":
            return jd in ("Equivalent", "Narrower")
        return jd in ("Equivalent", "Narrower", "Broader")

    scores = []; wts = []; compared = 0
    same_dir_hits = 0; inv_dir_hits = 0

    for pred, w in active_pred_freq.items():
        if w <= 0:
            continue
        dom_ref, rng_ref = pred2dr.get(pred, ("", ""))
        if not dom_ref and not rng_ref:
            continue

        blk = None
        for ref_key, b in rel_clusters.items():
            if ref_key_to_label(ref_key) == pred:
                blk = b
                break
        if blk is None:
            continue

        cands = get_topk_members(blk, top_k)
        chosen = None
        for c in cands:
            tl = clean_label(c.get("label"))
            if not tl:
                continue
            jd, ua = by_ref.get(pred, {}).get(tl, ("Unrelated", False))
            if ua and ok_j(jd):
                chosen = c
                break
        if chosen is None:
            continue

        meta = chosen.get("meta", {}) or {}
        dom_trace_list = meta.get("domain_classes", []) or []
        rng_trace_list = meta.get("range_classes", []) or []

        # Check same direction: any TRACE dom matches REF dom AND any TRACE rng matches REF rng
        dom_same = any(map_one_trace_class(d, dom_ref) for d in dom_trace_list) if dom_ref else True
        rng_same = any(map_one_trace_class(r, rng_ref) for r in rng_trace_list) if rng_ref else True
        same_ok = dom_same and rng_same

        # Check inverse direction: any TRACE dom matches REF rng AND any TRACE rng matches REF dom
        dom_inv = any(map_one_trace_class(d, rng_ref) for d in dom_trace_list) if rng_ref else True
        rng_inv = any(map_one_trace_class(r, dom_ref) for r in rng_trace_list) if dom_ref else True
        inv_ok = dom_inv and rng_inv

        any_ok = same_ok or inv_ok

        if same_ok: same_dir_hits += 1
        if inv_ok and not same_ok: inv_dir_hits += 1

        scores.append(1.0 if any_ok else 0.0)
        wts.append(float(w))
        compared += 1

    return {
        "dr_acc_weighted_any_direction": weighted_mean(scores, wts) if wts else 0.0,
        "dr_n_compared": compared,
        "dr_same_dir_hits": same_dir_hits,
        "dr_inverse_dir_hits": inv_dir_hits,
        "dr_mode": use_mode,
    }


# ============================================================
# Audit subset writer
# ============================================================
def write_audit_subset(
    *,
    kind: str,
    out_path: Path,
    weights: Dict[str,int],
    per_anchor: Dict[str,dict],
    llm_records_jsonl: Path,
    audit_n: int,
    prefer_missed: bool = True,
    mode: str = "compat",  # "exact" or "compat" or "gen"
) -> None:
    """
    Writes JSONL records you can manually audit later.
    """
    cov_col = {"exact":"covered_exact","compat":"covered_compat","gen":"covered_gen"}[mode]

    # load record index by ref_label
    recs = read_jsonl(llm_records_jsonl)
    rec_by_ref = {clean_label(r.get("ref_label")): r for r in recs}

    # rank anchors by weight
    anchors = [(a,w) for a,w in weights.items() if w > 0]
    anchors.sort(key=lambda x: x[1], reverse=True)

    selected=[]
    if prefer_missed:
        missed=[(a,w) for a,w in anchors if int(per_anchor.get(a,{}).get(cov_col,0)) == 0]
        selected.extend(missed[:audit_n])
        if len(selected) < audit_n:
            # fill with top covered
            covered=[(a,w) for a,w in anchors if int(per_anchor.get(a,{}).get(cov_col,0)) == 1]
            selected.extend(covered[:max(0, audit_n-len(selected))])
    else:
        selected = anchors[:audit_n]

    out_rows=[]
    for a,w in selected:
        out_rows.append({
            "kind": kind,
            "ref_label": a,
            "active_weight": int(w),
            "coverage_mode": mode,
            "covered": int(per_anchor.get(a,{}).get(cov_col,0)),
            "per_anchor": per_anchor.get(a,{}),
            "llm_record": rec_by_ref.get(a,{}),
            "human_label": "",
            "human_notes": "",
        })

    write_jsonl(out_path, out_rows)


# ============================================================
# Main evaluation routine (single ontology)
# ============================================================
def locate_default_inputs(
    *,
    data_root: Path,
    run_root: Path,
    ontology_num_or_key: str | int,
) -> Dict[str, Path]:
    data_root = Path(data_root).resolve()
    run_root = Path(run_root).resolve()
    ontology_key = resolve_ontology_key(data_root, ontology_num_or_key)

    ref_ontology = data_root / "dbpedia-webnlg" / "Raw" / "ontologies" / f"{ontology_key}_ontology.json"

    # prefer per-ontology gold if exists
    gold1 = run_root / "OntCompResults" / "Gold" / f"{ontology_key}_gold_triples.jsonl"
    gold2 = run_root / "OntCompResults" / "gold_triples.jsonl"
    gold = gold1 if gold1.exists() else gold2

    # prefer per-ontology clusters if exist
    base = run_root / "OntCompResults" / "AnchoredClusters" / ontology_key
    ent_clusters = base / "entity_anchored_clusters.json"
    rel_clusters = base / "relation_anchored_clusters.json"
    if not ent_clusters.exists():
        ent_clusters = run_root / "OntCompResults" / "AnchoredClusters" / "entity_anchored_clusters.json"
    if not rel_clusters.exists():
        rel_clusters = run_root / "OntCompResults" / "AnchoredClusters" / "relation_anchored_clusters.json"

    out_dir = run_root / "OntCompResults" / "SchemaEval" / ontology_key
    out_dir.mkdir(parents=True, exist_ok=True)

    return {
        "ontology_key": ontology_key,
        "ref_ontology": ref_ontology,
        "gold_triples": gold,
        "entity_clusters": ent_clusters,
        "relation_clusters": rel_clusters,
        "out_dir": out_dir,
    }

def run_schema_evaluation(
    *,
    data_root: Path,
    run_root: Path,
    ontology_num_or_key: str | int,
    cfg: EvalConfig,
) -> Path:
    inp = locate_default_inputs(data_root=data_root, run_root=run_root, ontology_num_or_key=ontology_num_or_key)
    ontology_key = inp["ontology_key"]
    out_dir = inp["out_dir"]

    # Load inputs
    ent_clusters, ent_global = load_anchored_clusters(inp["entity_clusters"])
    rel_clusters, rel_global = load_anchored_clusters(inp["relation_clusters"])

    ref_concepts, ref_rels = load_ref_ontology(inp["ref_ontology"])
    gold = load_gold_triples(inp["gold_triples"])
    active_sets = compute_active_sets(ref_rels, gold)

    # Build union weights (judge once, reuse for any split)
    # Relations: union across splits present in gold
    active_pred_union = Counter()
    active_concept_union = Counter()
    for sp, rec in active_sets.items():
        for p,c in rec["active_pred_freq"].items():
            active_pred_union[p] += int(c)
        for c,w in rec["active_concept_weight"].items():
            active_concept_union[c] += int(w)

    # Only consider concept anchors that exist in ent_clusters (avoid missing anchors)
    anchored_ref_concepts = {ref_key_to_label(k) for k in ent_clusters.keys()}
    active_concept_union_anchored = {c:int(w) for c,w in active_concept_union.items() if c in anchored_ref_concepts}

    # LLM backends
    rel_backend = make_backend(cfg.llm.use_llm, cfg.llm.prefer_dspy, cfg.llm.model, cfg.llm.max_tokens, step="rel_res")
    ent_backend = make_backend(cfg.llm.use_llm, cfg.llm.prefer_dspy, cfg.llm.model, cfg.llm.max_tokens, step="class_res")
    
    print("[LLM] rel_backend =", type(rel_backend).__name__)
    print("[LLM] ent_backend =", type(ent_backend).__name__)

    # Judge anchors (write FULL prompt+raw+parsed per anchor)
    rel_records = out_dir / "llm_relation_records.jsonl"
    ent_records = out_dir / "llm_concept_records.jsonl"

    rel_flat, rel_per_anchor = judge_kind(
        kind="relation",
        clusters=rel_clusters,
        active_weight_union=dict(active_pred_union),
        backend=rel_backend,
        cfg=cfg,
        out_records_jsonl=rel_records,
    )
    ent_flat, ent_per_anchor = judge_kind(
        kind="concept",
        clusters=ent_clusters,
        active_weight_union=active_concept_union_anchored,
        backend=ent_backend,
        cfg=cfg,
        out_records_jsonl=ent_records,
    )

        # Concept maps for domain/range metric
    concept_map_llm = build_llm_valid_concept_map(ent_flat)
    concept_map_auto = build_auto_concept_map_from_clusters(ent_clusters)

    # Merge: auto-map fills gaps where LLM map has no entry
    concept_map_merged = dict(concept_map_auto)
    concept_map_merged.update(concept_map_llm)  # LLM takes priority over auto

    # Per-split summary
    summary_rows=[]
    by_rel_rows=[]
    by_con_rows=[]

    # Prepare by_anchor tables (with weights per split)
    # Relations
    for ref_label, rec in rel_per_anchor.items():
        row = dict(rec)
        for sp in cfg.report_splits:
            row[f"active_weight_{sp}"] = int(active_sets.get(sp,{}).get("active_pred_freq",{}).get(ref_label, 0))
        by_rel_rows.append(row)

    # Concepts
    for ref_label, rec in ent_per_anchor.items():
        row = dict(rec)
        for sp in cfg.report_splits:
            row[f"active_weight_{sp}"] = int(active_sets.get(sp,{}).get("active_concept_weight",{}).get(ref_label, 0))
        by_con_rows.append(row)

    write_csv(out_dir / "by_relation.csv", by_rel_rows)
    write_csv(out_dir / "by_concept.csv", by_con_rows)

    # Main split loop
    for sp in cfg.report_splits:
        sp_rec = active_sets.get(sp, {"active_pred_freq":{}, "active_concept_weight":{}})
        active_pred = {k:int(v) for k,v in sp_rec["active_pred_freq"].items()}
        active_concept = {k:int(v) for k,v in sp_rec["active_concept_weight"].items()}
        active_concept_anch = {c:w for c,w in active_concept.items() if c in anchored_ref_concepts}

        # Coverage
        rel_cov_exact = compute_weighted_coverage(rel_per_anchor, active_pred, mode="exact")
        rel_cov_comp  = compute_weighted_coverage(rel_per_anchor, active_pred, mode="compat")
        rel_cov_gen   = compute_weighted_coverage(rel_per_anchor, active_pred, mode="gen")

        con_cov_exact = compute_weighted_coverage(ent_per_anchor, active_concept_anch, mode="exact")
        con_cov_comp  = compute_weighted_coverage(ent_per_anchor, active_concept_anch, mode="compat")
        con_cov_gen   = compute_weighted_coverage(ent_per_anchor, active_concept_anch, mode="gen")

        # Rank metrics (Compat is primary)
        rel_rank_comp = compute_rank_metrics(rel_per_anchor, active_pred, k=cfg.llm.top_k, mode="compat")
        con_rank_comp = compute_rank_metrics(ent_per_anchor, active_concept_anch, k=cfg.llm.top_k, mode="compat")

        # Candidate precision (Compat + Gen)
        rel_prec_comp = compute_candidate_precision(rel_flat, active_pred, allow_judgements=("Equivalent","Narrower"))
        rel_prec_gen  = compute_candidate_precision(rel_flat, active_pred, allow_judgements=("Equivalent","Narrower","Broader"))
        con_prec_comp = compute_candidate_precision(ent_flat, active_concept_anch, allow_judgements=("Equivalent","Narrower"))
        con_prec_gen  = compute_candidate_precision(ent_flat, active_concept_anch, allow_judgements=("Equivalent","Narrower","Broader"))

        # Refinement rate (superiority signal)
        rel_refine = compute_refinement_rate(rel_per_anchor, active_pred)
        con_refine = compute_refinement_rate(ent_per_anchor, active_concept_anch)


        dr = domain_range_accuracy_direction_relaxed(
            ref_rels=ref_rels,
            rel_clusters=rel_clusters,
            rel_per_anchor=rel_per_anchor,
            rel_flat_items=rel_flat,
            concept_map_llm=concept_map_merged,
            concept_map_auto=concept_map_auto,
            active_pred_freq=active_pred,
            top_k=cfg.llm.top_k,
            use_mode="compat",
            ref_concepts=ref_concepts,
            ent_flat_items=ent_flat,
        )


        
        # Similarity calibration (optional)
        rel_ap_comp = {"ap": None, "n": 0}
        con_ap_comp = {"ap": None, "n": 0}
        if cfg.compute_pr_curve:
            rel_ap_comp = compute_similarity_ap(
                rel_flat, active_pred, allow_judgements=("Equivalent","Narrower"),
                out_csv=(out_dir / f"sim_calibration_rel_{sp}.csv") if SKLEARN_OK else None,
                kind=f"relation_{sp}"
            )
            con_ap_comp = compute_similarity_ap(
                ent_flat, active_concept_anch, allow_judgements=("Equivalent","Narrower"),
                out_csv=(out_dir / f"sim_calibration_con_{sp}.csv") if SKLEARN_OK else None,
                kind=f"concept_{sp}"
            )

        summary_rows.append({
            "ontology_key": ontology_key,
            "split": sp,

            "n_ref_concepts_total": len(ref_concepts),
            "n_ref_relations_total": len(ref_rels),

            "n_active_ref_relations": sum(1 for _,w in active_pred.items() if w > 0),
            "n_active_ref_concepts_total_from_DR": sum(1 for _,w in active_concept.items() if w > 0),
            "n_active_ref_concepts_anchored": sum(1 for _,w in active_concept_anch.items() if w > 0),

            # Relation headline metrics (direction-relaxed; LLM-judged; threshold-free)
            "rel_cov_exact_w": rel_cov_exact,
            "rel_cov_compat_w": rel_cov_comp,
            "rel_cov_gen_w": rel_cov_gen,
            "rel_hits@k_compat_w": rel_rank_comp["hits_at_k"],
            "rel_mrr@k_compat_w": rel_rank_comp["mrr_at_k"],
            "rel_candidate_precision_compat": rel_prec_comp,
            "rel_candidate_precision_gen": rel_prec_gen,
            "rel_refinement_rate_only_narrower_w": rel_refine,

            # Concept headline metrics
            "con_cov_exact_w": con_cov_exact,
            "con_cov_compat_w": con_cov_comp,
            "con_cov_gen_w": con_cov_gen,
            "con_hits@k_compat_w": con_rank_comp["hits_at_k"],
            "con_mrr@k_compat_w": con_rank_comp["mrr_at_k"],
            "con_candidate_precision_compat": con_prec_comp,
            "con_candidate_precision_gen": con_prec_gen,
            "con_refinement_rate_only_narrower_w": con_refine,

            # Domain/Range (direction-relaxed)
            "rel_dr_acc_any_direction_w": dr["dr_acc_weighted_any_direction"],
            "rel_dr_n_compared": dr["dr_n_compared"],
            "rel_dr_same_dir_hits": dr["dr_same_dir_hits"],
            "rel_dr_inverse_dir_hits": dr["dr_inverse_dir_hits"],

            # Similarity calibration (optional)
            "rel_sim_AP_compat": rel_ap_comp.get("ap", None),
            "rel_sim_pairs_scored": rel_ap_comp.get("n", 0),
            "con_sim_AP_compat": con_ap_comp.get("ap", None),
            "con_sim_pairs_scored": con_ap_comp.get("n", 0),
        })

    # Write summary + metadata
    write_csv(out_dir / "summary.csv", summary_rows)
    write_json(out_dir / "summary.json", {
        "ontology_key": ontology_key,
        "paths": {
            "ref_ontology": str(inp["ref_ontology"]),
            "gold_triples": str(inp["gold_triples"]),
            "entity_clusters": str(inp["entity_clusters"]),
            "relation_clusters": str(inp["relation_clusters"]),
            "out_dir": str(out_dir),
        },
        "cluster_globals": {"entity": ent_global, "relation": rel_global},
        "config": {
            "llm": {
                "use_llm": cfg.llm.use_llm,
                "prefer_dspy": cfg.llm.prefer_dspy,
                "model": cfg.llm.model,
                "max_tokens": cfg.llm.max_tokens,
                "top_k": cfg.llm.top_k,
                "reuse_cached": cfg.llm.reuse_cached,
                "judge_inactive_anchors": cfg.llm.judge_inactive_anchors,
            },
            "report_splits": list(cfg.report_splits),
            "compute_pr_curve": cfg.compute_pr_curve,
            "audit_n": cfg.audit_n,
        },
        "notes": [
            "Direction is relaxed: inverse relations are not penalized in coverage or domain/range.",
            "Coverage is 3-tier: Exact (Equivalent), Compat (Equivalent/Narrower), Gen (Equivalent/Narrower/Broader).",
            "Gold triples are used only for active anchor selection and weighting; not for direct ontology construction.",
        ],
    })

    # Audit subsets (per split: only for TEST by default if present)
    for sp in cfg.report_splits:
        sp_rec = active_sets.get(sp, {"active_pred_freq":{}, "active_concept_weight":{}})
        active_pred = {k:int(v) for k,v in sp_rec["active_pred_freq"].items()}
        active_concept = {k:int(v) for k,v in sp_rec["active_concept_weight"].items()}
        active_concept_anch = {c:w for c,w in active_concept.items() if c in anchored_ref_concepts}

        write_audit_subset(
            kind="relation",
            out_path=out_dir / f"audit_subset_rel_{sp}.jsonl",
            weights=active_pred,
            per_anchor=rel_per_anchor,
            llm_records_jsonl=out_dir / "llm_relation_records.jsonl",
            audit_n=cfg.audit_n,
            prefer_missed=True,
            mode="compat",
        )
        write_audit_subset(
            kind="concept",
            out_path=out_dir / f"audit_subset_con_{sp}.jsonl",
            weights=active_concept_anch,
            per_anchor=ent_per_anchor,
            llm_records_jsonl=out_dir / "llm_concept_records.jsonl",
            audit_n=min(cfg.audit_n, 10),
            prefer_missed=True,
            mode="compat",
        )

    print("[OK] SchemaEval done →", out_dir / "summary.csv")
    return out_dir / "summary.csv"





#endregion#?   # TRACE ↔ REF Schema Evaluation Pipeline (KDD-ready, direction-relaxed)
