"""Build gold_triples.jsonl and anchored TRACE<->REF clusters for Text2KGBench.

Purpose:
    From a Text2KGBench ontology and a TRACE-KG run snapshot, construct the
    reference gold triples and the anchored entity/relation clusters that align
    TRACE-produced schema elements to the reference ontology (via embedding
    similarity + clustering).

Inputs:
    - Text2KGBench ground-truth / ontology data (dbpedia-webnlg).
    - A TRACE-KG run snapshot (KGs_from_Essays/.../KG_Run_xxx).

Outputs:
    - gold_triples.jsonl
    - entity_anchored_clusters.json, relation_anchored_clusters.json
    - summary.json

External tools / datasets:
    - sentence-transformers (SentenceTransformer), hdbscan, scikit-learn,
      numpy; umap is optional (used if importable).
    - Text2KGBench dbpedia-webnlg dataset.
"""
#region:#?    # Text2KGBench → gold_triples.jsonl  +  AnchoredClusters (TRACE↔REF)


# ==============================
# Text2KGBench → gold_triples.jsonl  +  AnchoredClusters (TRACE↔REF)
# (single integrated, notebook-friendly code)
# ==============================

from __future__ import annotations
from pathlib import Path
import json, re
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import numpy as np
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
import hdbscan

try:
    import umap
    UMAP_AVAILABLE = True
except Exception:
    UMAP_AVAILABLE = False


# ------------------------------------------------------------
# Small IO helpers
# ------------------------------------------------------------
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

def first_existing(cands: List[Path]) -> Optional[Path]:
    for p in cands:
        if p.exists():
            return p
    return None


# ------------------------------------------------------------
# Normalization / split inference
# ------------------------------------------------------------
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
# PART A) Build gold_triples.jsonl (train + valid + test)
# ============================================================
def locate_split_files(data_root: Path, ontology_key: str) -> Dict[str, Optional[Path]]:
    """
    train: Raw/train/ont_{key}_train.jsonl (has triples)
    valid: Raw/valid|dev|val/... (optional, has triples)
    test_text: Raw/test/ont_{key}_test.jsonl (usually text-only)
    test_gold: Raw/ground_truth/ont_{key}_ground_truth.jsonl (has test triples)
    """
    data_root = Path(data_root).resolve()
    raw = data_root / "dbpedia-webnlg" / "Raw"

    train = raw / "train" / f"ont_{ontology_key}_train.jsonl"

    valid_candidates = [
        raw / "valid" / f"ont_{ontology_key}_valid.jsonl",
        raw / "valid" / f"ont_{ontology_key}_dev.jsonl",
        raw / "dev"   / f"ont_{ontology_key}_dev.jsonl",
        raw / "val"   / f"ont_{ontology_key}_val.jsonl",
        raw / "val"   / f"ont_{ontology_key}_valid.jsonl",
    ]
    valid = next((p for p in valid_candidates if p.exists()), None)

    test_text = raw / "test" / f"ont_{ontology_key}_test.jsonl"
    test_gold = raw / "ground_truth" / f"ont_{ontology_key}_ground_truth.jsonl"

    return {
        "train": train,
        "valid": valid,
        "test_text": test_text if test_text.exists() else None,
        "test_gold": test_gold,
    }

def extract_triples_from_file(path: Path, split_override: Optional[str] = None) -> List[dict]:
    """
    Input rows:
      {"id": "...", "sent": "...", "triples":[{"sub","rel","obj"},...]}
    Output (one triple per row):
      {split, sentence_id, sent, subject, predicate, object}
    """
    rows = read_jsonl(path)
    out: List[dict] = []
    for j in rows:
        sid = j.get("id") or j.get("sentence_id") or ""
        sent = j.get("sent") or ""
        triples = j.get("triples", [])
        if not sid or not isinstance(triples, list):
            continue
        split = split_override or infer_split_from_id(str(sid))
        for t in triples:
            s = t.get("sub") or t.get("subject") or ""
            p = t.get("rel") or t.get("predicate") or ""
            o = t.get("obj") or t.get("object") or ""
            if not (s and p and o):
                continue
            out.append({
                "split": split,
                "sentence_id": sid,
                "sent": sent,
                "subject": s,
                "predicate": p,
                "object": o,
            })
    return out

def build_gold_triples_jsonl(
    *,
    data_root: Path,
    ontology_num_or_key: str | int,
    out_path: Path,
    include_train: bool = True,
    include_valid: bool = True,
    include_test: bool = True,
) -> Tuple[str, Dict[str,int]]:
    """
    Writes gold triples (train + valid + test) into one JSONL.
    Note: test triples come from Raw/ground_truth/*_ground_truth.jsonl
    """
    data_root = Path(data_root).resolve()
    out_path = Path(out_path).resolve()

    ontology_key = resolve_ontology_key(data_root, ontology_num_or_key)
    paths = locate_split_files(data_root, ontology_key)

    if include_train and not paths["train"].exists():
        raise FileNotFoundError(f"Train file not found: {paths['train']}")
    if include_test and not paths["test_gold"].exists():
        raise FileNotFoundError(f"Ground truth (test triples) not found: {paths['test_gold']}")

    all_rows: List[dict] = []
    if include_train:
        all_rows.extend(extract_triples_from_file(paths["train"], split_override="train"))
    if include_valid and paths["valid"] is not None and paths["valid"].exists():
        all_rows.extend(extract_triples_from_file(paths["valid"], split_override="valid"))
    if include_test:
        all_rows.extend(extract_triples_from_file(paths["test_gold"], split_override="test"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = {"train":0, "valid":0, "test":0, "all":len(all_rows)}
    for r in all_rows:
        sp = r.get("split","all")
        if sp in counts:
            counts[sp] += 1

    print(f"[gold] ontology_key={ontology_key}")
    print(f"[gold] wrote {len(all_rows)} triples → {out_path}")
    print("[gold] split counts:", counts)
    print("[gold] inputs:", {k: (str(v) if v else None) for k,v in paths.items()})
    return ontology_key, counts


# ============================================================
# PART B) Build anchored clusters (TRACE schema ↔ REF ontology)
# ============================================================
def locate_trace_class_file(root: Path) -> Path:
    cands = [
        root / "Schema" / "Classes" / "Cls_Res" / "Cls_Res_IterativeRuns" / "overall_summary" / "final_classes_resolved.json",
        root / "data"   / "Classes" / "Cls_Res" / "Cls_Res_IterativeRuns" / "overall_summary" / "final_classes_resolved.json",
        root / "Classes"/ "Cls_Res" / "Cls_Res_IterativeRuns" / "overall_summary" / "final_classes_resolved.json",
    ]
    p = first_existing(cands)
    if not p:
        raise FileNotFoundError("Could not find final_classes_resolved.json in expected TRACE folders.")
    return p

def locate_trace_relation_file(root: Path) -> Path:
    cands = [
        root / "Schema" / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.jsonl",
        root / "Schema" / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.json",
        root / "data"   / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.jsonl",
        root / "data"   / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.json",
        root / "data"   / "Relations" / "relations_resolved.jsonl",
        root / "data"   / "Relations" / "relations_resolved.json",
        root / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.jsonl",
        root / "Relations" / "Rel Res_IterativeRuns" / "overall_summary" / "relations_resolved.json",
    ]
    p = first_existing(cands)
    if not p:
        raise FileNotFoundError("Could not find relations_resolved.jsonl/json in expected TRACE folders.")
    return p

def load_trace_entity_classes(final_classes_path: Path, max_member_samples: int = 25) -> List[dict]:
    data = read_json(final_classes_path)
    if not isinstance(data, list):
        raise ValueError("final_classes_resolved.json must be a JSON list.")

    items=[]
    for rec in data:
        cls_label = clean_label(rec.get("class_label"))
        if not cls_label:
            continue
        cls_group = clean_label(rec.get("class_group"))
        cls_type_hint = clean_label(rec.get("class_type_hint"))
        cls_desc = clean_label(rec.get("class_description"))
        evidence = clean_label(rec.get("evidence_excerpt"))

        members = rec.get("members") or []
        member_names=[]
        member_evidence=[]
        for m in members:
            nm = clean_label(m.get("entity_name"))
            ds = clean_label(m.get("entity_description"))
            if nm:
                member_names.append(nm)
            if nm and ds:
                member_evidence.append(f"{nm}: {ds}")

        member_names = list(dict.fromkeys(member_names))[:max_member_samples]
        member_evidence = list(dict.fromkeys(member_evidence))[:max_member_samples]

        type_hint = " :: ".join([x for x in [cls_group, cls_type_hint] if x]) or "TRACE_CLASS"
        ev = evidence
        if member_evidence:
            ev = (ev + " | " if ev else "") + " ; ".join(member_evidence[:8])

        items.append({
            "source": "trace",
            "kind": "entity_class",
            "ref_anchor_ok": False,
            "label": cls_label,
            "desc": cls_desc,
            "type_hint": type_hint,
            "evidence": ev,
            "members": " ; ".join(member_names),
            "meta": {
                "class_group": cls_group,
                "class_type_hint": cls_type_hint,
                "confidence": rec.get("confidence"),
                "candidate_id": rec.get("candidate_id") or rec.get("candidate_ids"),
            }
        })
    return items

def load_trace_relations(rel_path: Path, max_surface_samples: int = 25, max_ev_samples: int = 20) -> List[dict]:
    rows = read_jsonl(rel_path) if rel_path.suffix.lower()==".jsonl" else read_json(rel_path)
    if isinstance(rows, dict) and "relations" in rows:
        rows = rows["relations"]
    if not isinstance(rows, list):
        raise ValueError("relations_resolved must be a list or jsonl.")

    agg = {}
    for r in rows:
        canon = clean_label(r.get("canonical_rel_name") or r.get("relation_name"))
        if not canon:
            continue
        rec = agg.setdefault(canon, {
            "canon": canon,
            "canon_desc": clean_label(r.get("canonical_rel_desc") or ""),
            "rel_cls": clean_label(r.get("rel_cls") or ""),
            "rel_cls_group": clean_label(r.get("rel_cls_group") or r.get("rel_hint_type") or ""),
            "surfaces": [],
            "evidence_excerpts": [],
            "domain_classes": [],
            "range_classes": [],
            "examples": [],
            "count": 0,
        })
        rec["count"] += 1

        surf = clean_label(r.get("relation_surface") or "")
        if surf:
            rec["surfaces"].append(surf)

        ev = clean_label(r.get("evidence_excerpt") or "")
        if ev:
            rec["evidence_excerpts"].append(ev)

        dcls = clean_label(r.get("subject_class_label") or "")
        rcls = clean_label(r.get("object_class_label") or "")
        if dcls: rec["domain_classes"].append(dcls)
        if rcls: rec["range_classes"].append(rcls)

        sname = clean_label(r.get("subject_entity_name") or "")
        oname = clean_label(r.get("object_entity_name") or "")
        if sname and oname:
            rec["examples"].append(f"{sname} -> {oname}")

    items=[]
    for canon, rec in agg.items():
        surfaces = list(dict.fromkeys(rec["surfaces"]))[:max_surface_samples]
        excerpts = list(dict.fromkeys(rec["evidence_excerpts"]))[:max_ev_samples]
        dclasses = sorted(set(rec["domain_classes"]))
        rclasses = sorted(set(rec["range_classes"]))

        desc_parts=[]
        if rec["canon_desc"]:
            desc_parts.append(rec["canon_desc"])
        if dclasses or rclasses:
            desc_parts.append(f"domain={dclasses[:6]}; range={rclasses[:6]}")
        desc = " | ".join(desc_parts)

        type_hint = " :: ".join([x for x in [rec["rel_cls_group"], rec["rel_cls"]] if x]) or "TRACE_REL"

        ev_parts=[]
        if excerpts:
            ev_parts.append(" ; ".join(excerpts[:8]))
        ex_pairs = list(dict.fromkeys(rec["examples"]))[:10]
        if ex_pairs:
            ev_parts.append("examples=" + " ; ".join(ex_pairs[:6]))
        evidence = " | ".join(ev_parts)

        items.append({
            "source": "trace",
            "kind": "relation",
            "ref_anchor_ok": False,
            "label": canon,
            "desc": desc,
            "type_hint": type_hint,
            "evidence": evidence,
            "members": " ; ".join(surfaces),
            "meta": {
                "canonical_rel_desc": rec["canon_desc"],
                "rel_cls_group": rec["rel_cls_group"],
                "rel_cls": rec["rel_cls"],
                "count": rec["count"],
                "domain_classes": dclasses,
                "range_classes": rclasses,
            }
        })
    return items

def load_ref_ontology(ref_path: Path) -> Tuple[List[dict], List[dict], Dict[str, Tuple[str,str]]]:
    data = read_json(ref_path)
    concepts = data.get("concepts", [])
    relations = data.get("relations", [])

    ref_classes=[]
    for c in concepts:
        lbl = clean_label(c.get("label") or c.get("qid") or "")
        if not lbl:
            continue
        ref_classes.append({
            "source":"ref",
            "kind":"entity_class",
            "ref_anchor_ok":True,
            "label": lbl,
            "desc": "",
            "type_hint":"REF_ONTOLOGY",
            "evidence":"",
            "members":"",
            "meta":{"ref_qid": c.get("qid"), "ref_label": lbl}
        })

    ref_rels=[]
    rel_dr={}
    for r in relations:
        lbl = clean_label(r.get("label") or r.get("pid") or "")
        if not lbl:
            continue
        dom = clean_label(r.get("domain") or "")
        rng = clean_label(r.get("range") or "")
        rel_dr[lbl] = (dom, rng)
        ref_rels.append({
            "source":"ref",
            "kind":"relation",
            "ref_anchor_ok":True,
            "label": lbl,
            "desc": (f"domain={dom}; range={rng}" if (dom or rng) else ""),
            "type_hint":"REF_ONTOLOGY",
            "evidence":"",
            "members":"",
            "meta":{"ref_pid": r.get("pid"), "domain": dom, "range": rng}
        })

    def dedup(items):
        seen=set(); out=[]
        for it in items:
            if it["label"] in seen:
                continue
            seen.add(it["label"]); out.append(it)
        return out

    return dedup(ref_classes), dedup(ref_rels), rel_dr

def load_gold_triples_for_context(gold_path: Path, context_split: str = "all") -> List[dict]:
    """
    context_split in {"all","train","valid","test","train+valid"}
    """
    rows = read_jsonl(gold_path)
    out=[]
    for r in rows:
        sid = clean_label(r.get("sentence_id") or r.get("id") or "")
        sp  = clean_label(r.get("split") or "") or infer_split_from_id(sid)

        keep = (context_split == "all") or (sp == context_split)
        if context_split == "train+valid":
            keep = sp in ("train", "valid")
        if not keep:
            continue

        sub = clean_label(r.get("subject") or r.get("sub") or "")
        pred = clean_label(r.get("predicate") or r.get("rel") or "")
        obj = clean_label(r.get("object") or r.get("obj") or "")
        if pred and (sub or obj):
            out.append({"split": sp, "sentence_id": sid, "sub": sub, "pred": pred, "obj": obj})
    return out

def build_gold_index(gold_rows: List[dict], k_per_rel: int = 25) -> Tuple[Dict[str,List[str]], Dict[str,List[str]], Dict[str,List[str]]]:
    rel2pairs=defaultdict(list)
    rel2subs=defaultdict(list)
    rel2objs=defaultdict(list)
    for r in gold_rows:
        p=r["pred"]; s=r["sub"]; o=r["obj"]
        if p:
            if s and o:
                rel2pairs[p].append(f"{s} -> {o}")
            if s:
                rel2subs[p].append(s)
            if o:
                rel2objs[p].append(o)
    for d in (rel2pairs, rel2subs, rel2objs):
        for k,v in list(d.items()):
            d[k] = list(dict.fromkeys(v))[:k_per_rel]
    return rel2pairs, rel2subs, rel2objs

def attach_ref_members_from_gold(ref_classes, ref_rels, rel_domain_range, gold_rel2pairs, gold_rel2subs, gold_rel2objs, max_members=25):
    # relations: examples
    for it in ref_rels:
        p = it["label"]
        ex = gold_rel2pairs.get(p, [])
        if ex:
            it["members"] = " ; ".join(ex[:max_members])
            it["evidence"] = f"{len(ex)} gold examples (sample): " + " ; ".join(ex[:10])

    # concepts: instances derived via domain/range of predicates
    dom_map=defaultdict(list)
    rng_map=defaultdict(list)
    for p,(d,r) in rel_domain_range.items():
        if d: dom_map[d].append(p)
        if r: rng_map[r].append(p)

    for it in ref_classes:
        c = it["label"]
        mem=[]
        for p in dom_map.get(c, []):
            mem += gold_rel2subs.get(p, [])
        for p in rng_map.get(c, []):
            mem += gold_rel2objs.get(p, [])
        mem = list(dict.fromkeys(mem))[:max_members]
        if mem:
            it["members"] = " ; ".join(mem)
            it["evidence"] = f"{len(mem)} instances from gold (sample): " + " ; ".join(mem[:10])

def embed_items(model: SentenceTransformer, items: List[dict], weights: Dict[str,float]) -> np.ndarray:
    N=len(items)
    if N==0:
        return np.zeros((0,384), dtype=np.float32)

    def col(k):
        return [str((it.get(k) or "")).strip()[:1600] for it in items]

    buckets = {
        "label": col("label"),
        "desc": col("desc"),
        "type_hint": col("type_hint"),
        "evidence": col("evidence"),
        "members": col("members"),
    }

    embs={}
    D=None
    for k,txts in buckets.items():
        if any(t for t in txts):
            e=model.encode(txts, normalize_embeddings=True, show_progress_bar=False)
            embs[k]=np.asarray(e, dtype=np.float32)
            D=embs[k].shape[1]
        else:
            embs[k]=None

    if D is None:
        raise ValueError("All text buckets empty; cannot embed.")

    for k in buckets.keys():
        if embs[k] is None:
            embs[k]=np.zeros((N,D), dtype=np.float32)

    w={k: float(weights.get(k,0.0)) for k in buckets.keys()}
    W=sum(max(0.0,x) for x in w.values())
    if W<=0:
        raise ValueError("Weights sum to 0.")
    for k in w:
        w[k]=max(0.0,w[k])/W

    X = sum(w[k]*embs[k] for k in buckets.keys())
    X = normalize(X, axis=1)
    return X

def run_hdbscan_diag(emb: np.ndarray, min_cluster_size=3, min_samples=2, use_umap=True):
    X=emb
    N=X.shape[0]
    if use_umap and UMAP_AVAILABLE and N>=6:
        comp=min(15, max(2, N-2))
        neigh=min(15, max(2, N-1))
        try:
            reducer=umap.UMAP(n_components=comp, n_neighbors=neigh, min_dist=0.1, metric="cosine", random_state=42)
            Xr=reducer.fit_transform(X)
            if Xr.shape[0]==N:
                X=Xr
        except Exception:
            X=emb

    clusterer=hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom"
    )
    return clusterer.fit_predict(X)


def anchored_assign(ref_items, trace_items, ref_emb, trace_emb, min_sim=0.20, max_anchors_per_trace=3):
    """
    Assign each TRACE item to its top-K best REF anchors (not just the single best).
    This allows a TRACE class like 'Cinematographer' to appear under both 'Person' and 'Cinematography'.
    """
    S = trace_emb @ ref_emb.T if len(trace_items) and len(ref_items) else np.zeros((len(trace_items), max(len(ref_items),1)))

    clusters = {}
    for r in ref_items:
        rid = f"REF::{r['kind']}::{r['label']}"
        clusters[rid] = {"anchor": r, "members": [], "stats": {"n_trace": 0, "dropped": 0}}

    dropped_total = 0
    for i, t in enumerate(trace_items):
        sims = S[i]
        # Get top-K ref indices by similarity
        if max_anchors_per_trace >= len(ref_items):
            top_indices = np.argsort(-sims)
        else:
            top_indices = np.argpartition(-sims, max_anchors_per_trace)[:max_anchors_per_trace]
            top_indices = top_indices[np.argsort(-sims[top_indices])]

        assigned = False
        for j in top_indices:
            sim = float(sims[j])
            if sim < min_sim:
                break
            rid = f"REF::{ref_items[int(j)]['kind']}::{ref_items[int(j)]['label']}"
            t2 = dict(t)
            t2["anchor_label"] = ref_items[int(j)]["label"]
            t2["anchor_sim"] = sim
            clusters[rid]["members"].append(t2)
            clusters[rid]["stats"]["n_trace"] += 1
            assigned = True

        if not assigned:
            # Count as dropped against the best ref anchor
            best_j = int(np.argmax(sims)) if len(ref_items) else 0
            rid = f"REF::{ref_items[best_j]['kind']}::{ref_items[best_j]['label']}" if ref_items else "_none_"
            if rid in clusters:
                clusters[rid]["stats"]["dropped"] += 1
            dropped_total += 1

    clusters["_global"] = {"min_sim": float(min_sim), "dropped_total": int(dropped_total)}
    return clusters



def build_gold_and_anchored_clusters(
    *,
    data_root: Path,
    run_root: Path,
    ontology_num_or_key: str | int,
    # gold output (per ontology)
    gold_out_dir: Optional[Path] = None,
    include_train: bool = True,
    include_valid: bool = True,
    include_test: bool = True,
    # anchored clusters
    context_split_for_ref_evidence: str = "train+valid",  # recommended: avoid test leakage
    min_sim: float = 0.10,
    out_dir: Optional[Path] = None,
    also_write_flat: bool = True,
) -> Path:
    """
    One-shot:
      (1) build gold triples jsonl (train/valid/test)
      (2) build anchored clusters for THIS ontology using TRACE schema in run_root
    Returns the per-ontology anchored-clusters directory.
    """
    data_root = Path(data_root).resolve()
    run_root = Path(run_root).resolve()

    ontology_key = resolve_ontology_key(data_root, ontology_num_or_key)

    # --- gold path (per ontology) ---
    gold_out_dir = Path(gold_out_dir).resolve() if gold_out_dir else (run_root / "OntCompResults" / "Gold")
    gold_out_dir.mkdir(parents=True, exist_ok=True)
    gold_out_path = gold_out_dir / f"{ontology_key}_gold_triples.jsonl"

    # build gold
    _key, counts = build_gold_triples_jsonl(
        data_root=data_root,
        ontology_num_or_key=ontology_key,
        out_path=gold_out_path,
        include_train=include_train,
        include_valid=include_valid,
        include_test=include_test,
    )

    # (optional) backward-compatible copy (the evaluator default path many scripts use)
    compat_gold = run_root / "OntCompResults" / "gold_triples.jsonl"
    compat_gold.parent.mkdir(parents=True, exist_ok=True)
    compat_gold.write_text(gold_out_path.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    print(f"[gold] wrote compat copy → {compat_gold}")

    # --- locate REF ontology ---
    ref_ontology = data_root / "dbpedia-webnlg" / "Raw" / "ontologies" / f"{ontology_key}_ontology.json"
    if not ref_ontology.exists():
        raise FileNotFoundError(f"REF ontology not found: {ref_ontology}")

    # --- output dir ---
    out_dir = Path(out_dir).resolve() if out_dir else (run_root / "OntCompResults" / "AnchoredClusters" / ontology_key)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- locate TRACE canonical files ---
    trace_class_path = locate_trace_class_file(run_root)
    trace_rel_path   = locate_trace_relation_file(run_root)

    print("\n[cluster] ontology_key:", ontology_key)
    print("[cluster] TRACE class file:", trace_class_path)
    print("[cluster] TRACE rel file  :", trace_rel_path)
    print("[cluster] REF ontology    :", ref_ontology)
    print("[cluster] GOLD (context)  :", gold_out_path)
    print("[cluster] context_split_for_ref_evidence:", context_split_for_ref_evidence)
    print("[cluster] out_dir:", out_dir)

    # --- load TRACE pools ---
    trace_ent_items = load_trace_entity_classes(trace_class_path)
    trace_rel_items = load_trace_relations(trace_rel_path)

    # --- load REF pools ---
    ref_ent_items, ref_rel_items, ref_rel_dr = load_ref_ontology(ref_ontology)

    # --- attach REF evidence from gold (split-aware) ---
    gold_rows_ctx = load_gold_triples_for_context(gold_out_path, context_split=context_split_for_ref_evidence)
    gold_rel2pairs, gold_rel2subs, gold_rel2objs = build_gold_index(gold_rows_ctx)
    attach_ref_members_from_gold(ref_ent_items, ref_rel_items, ref_rel_dr, gold_rel2pairs, gold_rel2subs, gold_rel2objs)

    # --- embeddings ---
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    ENT_WEIGHTS = {"label":0.45, "desc":0.20, "type_hint":0.15, "evidence":0.10, "members":0.10}
    REL_WEIGHTS = {"label":0.45, "desc":0.20, "type_hint":0.15, "evidence":0.10, "members":0.10}

    ref_ent_emb   = embed_items(model, ref_ent_items, ENT_WEIGHTS)
    trace_ent_emb = embed_items(model, trace_ent_items, ENT_WEIGHTS)
    ref_rel_emb   = embed_items(model, ref_rel_items, REL_WEIGHTS)
    trace_rel_emb = embed_items(model, trace_rel_items, REL_WEIGHTS)

    # pooled hdbscan labels (diagnostic only)
    ent_pool = ref_ent_items + trace_ent_items
    ent_pool_emb = np.vstack([ref_ent_emb, trace_ent_emb]) if len(ent_pool) else np.zeros((0,384), np.float32)
    ent_labels = run_hdbscan_diag(ent_pool_emb) if ent_pool_emb.shape[0] else np.array([])

    rel_pool = ref_rel_items + trace_rel_items
    rel_pool_emb = np.vstack([ref_rel_emb, trace_rel_emb]) if len(rel_pool) else np.zeros((0,384), np.float32)
    rel_labels = run_hdbscan_diag(rel_pool_emb) if rel_pool_emb.shape[0] else np.array([])

    # anchored clusters
    ent_clusters = anchored_assign(ref_ent_items, trace_ent_items, ref_ent_emb, trace_ent_emb, min_sim=min_sim)
    rel_clusters = anchored_assign(ref_rel_items, trace_rel_items, ref_rel_emb, trace_rel_emb, min_sim=min_sim)

    # write pools with diag labels
    ent_rows=[]
    for i,it in enumerate(ent_pool):
        row=dict(it)
        row["hdbscan_label"]=int(ent_labels[i]) if ent_labels.size else -1
        ent_rows.append(row)
    write_jsonl(out_dir / "entity_pool_with_hdbscan_labels.jsonl", ent_rows)

    rel_rows=[]
    for i,it in enumerate(rel_pool):
        row=dict(it)
        row["hdbscan_label"]=int(rel_labels[i]) if rel_labels.size else -1
        rel_rows.append(row)
    write_jsonl(out_dir / "relation_pool_with_hdbscan_labels.jsonl", rel_rows)

    # write clusters
    write_json(out_dir / "entity_anchored_clusters.json", ent_clusters)
    write_json(out_dir / "relation_anchored_clusters.json", rel_clusters)

    summary = {
        "ontology_key": ontology_key,
        "gold_counts": counts,
        "paths": {
            "trace_final_classes_resolved": str(trace_class_path),
            "trace_relations_resolved": str(trace_rel_path),
            "ref_ontology": str(ref_ontology),
            "gold_triples": str(gold_out_path),
            "compat_gold_triples": str(compat_gold),
            "out_dir": str(out_dir),
        },
        "counts": {
            "ref_concepts": len(ref_ent_items),
            "ref_relations": len(ref_rel_items),
            "trace_classes": len(trace_ent_items),
            "trace_relations": len(trace_rel_items),
            "gold_triples_rows_used_for_context": len(gold_rows_ctx),
        },
        "anchored": {
            "min_sim": ent_clusters["_global"]["min_sim"],
            "entity_dropped": ent_clusters["_global"]["dropped_total"],
            "relation_dropped": rel_clusters["_global"]["dropped_total"],
        },
        "context_split_for_ref_evidence": context_split_for_ref_evidence,
    }
    write_json(out_dir / "summary.json", summary)

    # backward-compatible flat copies (some of your older scripts read these)
    if also_write_flat:
        flat_dir = run_root / "OntCompResults" / "AnchoredClusters"
        flat_dir.mkdir(parents=True, exist_ok=True)
        write_json(flat_dir / "entity_anchored_clusters.json", ent_clusters)
        write_json(flat_dir / "relation_anchored_clusters.json", rel_clusters)
        write_json(flat_dir / "summary.json", summary)

    print("\n[OK] gold + anchored clusters ready.")
    print(" - gold:", gold_out_path)
    print(" - entity clusters:", out_dir / "entity_anchored_clusters.json")
    print(" - relation clusters:", out_dir / "relation_anchored_clusters.json")
    print(" - summary:", out_dir / "summary.json")
    return out_dir


#endregion#?  # Text2KGBench → gold_triples.jsonl  +  AnchoredClusters (TRACE↔REF)
