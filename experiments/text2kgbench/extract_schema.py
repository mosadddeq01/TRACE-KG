"""Schema extraction CLI for a produced TRACE-KG snapshot.

Purpose:
    Build entity/relation schema trees, domain/range tables and a detailed
    relations report from a KG snapshot directory. This is the canonical
    schema extractor used by the Text2KGBench experiment (imported as a module
    by run_multi_ontology.py and runnable directly as a CLI).

Inputs:
    - --input-dir: KG snapshot directory containing Classes/, Relations/, KG/.

Outputs (under --output-dir, default <input-dir>/Schema):
    - entity_schema_tree.txt, relation_schema_tree.txt (+ *_extended.txt)
    - domain_range_by_canonical_rel.json / .csv
    - data_properties_schema.json, duplicate_edges_report.json

External tools / datasets:
    - Standard library only (argparse, csv, json).
"""
from __future__ import annotations

#region:#?     Schema Extraction

#!/usr/bin/env python3
"""
Schema Extraction from a produced KG snapshot.

Usage:
  python run_schema_extraction.py --input-dir <path_to_KG_snapshot> --output-dir <path_to_output_Schema>

Example:
  python run_schema_extraction.py \
    --input-dir Experiments/MYNE/Ex4_T2KGBench/KGs_from_Essays/KG_Ont_19_film \
    --output-dir Experiments/MYNE/Ex4_T2KGBench/KGs_from_Essays/KG_Ont_19_film/Schema

The input-dir should be a KG snapshot directory containing subdirectories like:
  Classes/, Relations/, KG/, Entities/

The output-dir will contain the schema artifacts:
  entity_schema_tree.txt, relation_schema_tree.txt, domain_range_by_canonical_rel.json, etc.
"""

import argparse
import csv
import json
import re
from collections import defaultdict, Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -------------------------
# Small IO helpers
# -------------------------

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:
                continue
    return items


def _safe_json_loads(s: Any, default: Any) -> Any:
    if s is None:
        return default
    if isinstance(s, (dict, list)):
        return s
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    if not s:
        return default
    try:
        return json.loads(s)
    except Exception:
        return default


def _first_existing_in(base: Path, candidates: List[str]) -> Optional[Path]:
    """Search for the first existing file among candidates, relative to base."""
    for rel in candidates:
        p = (base / rel).resolve()
        if p.exists():
            return p
    return None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# -------------------------
# Normalization helpers
# -------------------------

def _norm(s: Any, fallback: str = "") -> str:
    if s is None:
        return fallback
    s = str(s).strip()
    return s if s else fallback


def _norm_upper(s: Any, fallback: str = "") -> str:
    return _norm(s, fallback=fallback).upper()


def _first_non_empty(*vals: Any) -> Optional[Any]:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, str) and v.strip() == "":
            continue
        return v
    return None


_INTERNAL_ID_RE = re.compile(r"^(En|Can|Cls|ClsR|ClsC|RelR)_[0-9a-fA-F]{8}$")


def _looks_like_internal_id(s: str) -> bool:
    return bool(_INTERNAL_ID_RE.match((s or "").strip()))


# -------------------------
# Records
# -------------------------

@dataclass
class EntityRec:
    entity_id: str
    entity_name: str
    entity_description: str
    entity_type_hint: str
    class_label: str
    class_group: str
    node_properties: List[Dict[str, Any]]


@dataclass
class RelRec:
    relation_id: str
    subject_entity_id: str
    object_entity_id: str
    canonical_rel_name: str
    canonical_rel_desc: str
    rel_cls: str
    rel_cls_group: str
    qualifiers: Dict[str, Any]
    raw_relation_name: str


# -------------------------
# Loaders
# -------------------------

def load_entities(path: Path) -> Tuple[List[EntityRec], Dict[str, EntityRec]]:
    entities: List[EntityRec] = []

    if path.suffix.lower() == ".jsonl":
        raw = _read_jsonl(path)
        for obj in raw:
            nested_ent = obj.get("entity") or {}
            eid = _norm(_first_non_empty(obj.get("entity_id"), obj.get("id"), nested_ent.get("id"), nested_ent.get("entity_id")))
            if not eid:
                continue

            name_val = _first_non_empty(
                nested_ent.get("entity_name"), nested_ent.get("name"), nested_ent.get("canonical_name"),
                obj.get("entity_name"), obj.get("canonical_name"), obj.get("name"), obj.get("label"),
            )
            desc_val = _first_non_empty(
                nested_ent.get("entity_description"), nested_ent.get("description"),
                obj.get("entity_description"), obj.get("description"),
            )
            type_val = _first_non_empty(
                nested_ent.get("entity_type_hint"), obj.get("entity_type_hint"), obj.get("type_hint"), obj.get("type"),
            )
            cls_label_val = _first_non_empty(obj.get("class_label"), nested_ent.get("_class_label"), obj.get("_class_label"))
            cls_group_val = _first_non_empty(obj.get("class_group"), nested_ent.get("_class_group"), obj.get("_class_group"))
            node_props = _first_non_empty(nested_ent.get("node_properties"), obj.get("node_properties"), [])
            if not isinstance(node_props, list):
                node_props = []

            entities.append(EntityRec(
                entity_id=eid, entity_name=_norm(name_val, fallback=""),
                entity_description=_norm(desc_val, fallback=""), entity_type_hint=_norm(type_val, fallback=""),
                class_label=_norm(cls_label_val, fallback="TBD"), class_group=_norm(cls_group_val, fallback="TBD"),
                node_properties=node_props,
            ))

    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                eid = _norm(_first_non_empty(row.get("entity_id"), row.get("id"), row.get("node_id")))
                if not eid:
                    continue
                node_props = _safe_json_loads(row.get("node_properties"), default=[])
                if not isinstance(node_props, list):
                    node_props = []
                name_val = _first_non_empty(row.get("entity_name"), row.get("name"), row.get("canonical_name"), row.get("label"))
                desc_val = _first_non_empty(row.get("entity_description"), row.get("description"))
                type_val = _first_non_empty(row.get("entity_type_hint"), row.get("type_hint"), row.get("type"))
                entities.append(EntityRec(
                    entity_id=eid, entity_name=_norm(name_val, fallback=""),
                    entity_description=_norm(desc_val, fallback=""), entity_type_hint=_norm(type_val, fallback=""),
                    class_label=_norm(row.get("class_label"), fallback="TBD"),
                    class_group=_norm(row.get("class_group"), fallback="TBD"),
                    node_properties=node_props,
                ))
    else:
        raise ValueError(f"Unsupported entities file: {path}")

    by_id = {e.entity_id: e for e in entities}
    return entities, by_id


def load_relations(path: Path) -> List[RelRec]:
    rels: List[RelRec] = []

    if path.suffix.lower() == ".jsonl":
        raw = _read_jsonl(path)
        for r in raw:
            rid = _norm(r.get("relation_id") or r.get("id") or r.get("rid") or ("RelR_" + _norm(r.get("relation_name"), fallback="")))
            sid = _norm(r.get("subject_entity_id") or r.get("start_id") or r.get("start"))
            oid = _norm(r.get("object_entity_id") or r.get("end_id") or r.get("end"))
            if not (rid and sid and oid):
                continue
            raw_name = _norm(r.get("relation_name") or r.get("raw_relation_name") or "")
            canonical = _norm(r.get("canonical_rel_name"), fallback=_norm(r.get("relation_name"), fallback="TBD"))
            rels.append(RelRec(
                relation_id=rid, subject_entity_id=sid, object_entity_id=oid,
                canonical_rel_name=canonical, canonical_rel_desc=_norm(r.get("canonical_rel_desc")),
                rel_cls=_norm(r.get("rel_cls"), fallback="TBD"),
                rel_cls_group=_norm_upper(r.get("rel_cls_group"), fallback=_norm_upper(r.get("rel_hint_type"), fallback="TBD")),
                qualifiers=(r.get("qualifiers") if isinstance(r.get("qualifiers"), dict) else {}),
                raw_relation_name=raw_name,
            ))

    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = _norm(row.get("relation_id"))
                sid = _norm(row.get("start_id") or row.get("subject_entity_id"))
                oid = _norm(row.get("end_id") or row.get("object_entity_id"))
                if not (rid and sid and oid):
                    continue
                qualifiers = _safe_json_loads(row.get("qualifiers"), default={})
                if not isinstance(qualifiers, dict):
                    qualifiers = {}
                raw_name = _norm(row.get("relation_name") or row.get("raw_relation_name") or "")
                canonical = _norm(row.get("canonical_rel_name"), fallback=_norm(row.get("relation_name"), fallback="TBD"))
                rels.append(RelRec(
                    relation_id=rid, subject_entity_id=sid, object_entity_id=oid,
                    canonical_rel_name=canonical, canonical_rel_desc=_norm(row.get("canonical_rel_desc")),
                    rel_cls=_norm(row.get("rel_cls"), fallback="TBD"),
                    rel_cls_group=_norm_upper(row.get("rel_cls_group"), fallback="TBD"),
                    qualifiers=qualifiers, raw_relation_name=raw_name,
                ))
    else:
        raise ValueError(f"Unsupported relations file: {path}")

    return rels


# -------------------------
# Schema builders
# -------------------------

def build_entity_tree(entities: List[EntityRec]) -> Dict[str, Dict[str, List[str]]]:
    tree: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for e in entities:
        tree[e.class_group][e.class_label].append(e.entity_id)
    return tree


def build_entity_tree_extended(entities: List[EntityRec]) -> Dict[str, Dict[str, List[Tuple[str, str]]]]:
    tree: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for e in entities:
        name = (e.entity_name or "").strip()
        if not name or _looks_like_internal_id(name):
            desc = (e.entity_description or "").strip()
            if desc and not _looks_like_internal_id(desc):
                name = desc[:80] + ("…" if len(desc) > 80 else "")
            else:
                name = ""
        tree[e.class_group][e.class_label].append((e.entity_id, name))
    return tree


def build_relation_tree(rels: List[RelRec]) -> Dict[str, Dict[str, Dict[str, int]]]:
    tree: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in rels:
        tree[r.rel_cls_group][r.rel_cls][r.canonical_rel_name] += 1
    return tree


def build_relation_tree_extended(rels: List[RelRec]) -> Dict[str, Dict[str, Dict[str, Dict[str, int]]]]:
    tree: Dict[str, Dict[str, Dict[str, Dict[str, int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    for r in rels:
        raw = r.raw_relation_name if r.raw_relation_name else "<raw:N/A>"
        tree[r.rel_cls_group][r.rel_cls][r.canonical_rel_name][raw] += 1
    return tree


def compute_domain_range(rels: List[RelRec], ent_by_id: Dict[str, EntityRec]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rels:
        pred = r.canonical_rel_name or "TBD"
        subj = ent_by_id.get(r.subject_entity_id)
        obj = ent_by_id.get(r.object_entity_id)
        subj_cls = subj.class_label if subj else "TBD"
        subj_grp = subj.class_group if subj else "TBD"
        obj_cls = obj.class_label if obj else "TBD"
        obj_grp = obj.class_group if obj else "TBD"
        rec = out.setdefault(pred, {
            "canonical_rel_name": pred, "rel_cls_groups": set(), "rel_classes": set(),
            "domain_class_groups": set(), "domain_classes": set(),
            "range_class_groups": set(), "range_classes": set(), "count": 0, "example_pairs": set(),
        })
        rec["rel_cls_groups"].add(r.rel_cls_group or "TBD")
        rec["rel_classes"].add(r.rel_cls or "TBD")
        rec["domain_class_groups"].add(subj_grp)
        rec["domain_classes"].add(subj_cls)
        rec["range_class_groups"].add(obj_grp)
        rec["range_classes"].add(obj_cls)
        rec["count"] += 1
        rec["example_pairs"].add((subj_cls, obj_cls))
    for pred, rec in out.items():
        rec["rel_cls_groups"] = sorted(rec["rel_cls_groups"])
        rec["rel_classes"] = sorted(rec["rel_classes"])
        rec["domain_class_groups"] = sorted(rec["domain_class_groups"])
        rec["domain_classes"] = sorted(rec["domain_classes"])
        rec["range_class_groups"] = sorted(rec["range_class_groups"])
        rec["range_classes"] = sorted(rec["range_classes"])
        rec["example_pairs"] = sorted(list(rec["example_pairs"]))[:25]
    return out


def extract_data_properties(entities: List[EntityRec]) -> Dict[str, Any]:
    global_counts = Counter()
    per_class_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for e in entities:
        for p in (e.node_properties or []):
            if not isinstance(p, dict):
                continue
            name = _norm(p.get("prop_name"))
            if not name:
                continue
            global_counts[name] += 1
            per_class_counts[(e.class_group, e.class_label)][name] += 1
    return {
        "global_property_counts": dict(global_counts.most_common()),
        "per_class_property_counts": {
            f"{grp} :: {lbl}": dict(cnt.most_common())
            for (grp, lbl), cnt in per_class_counts.items()
        }
    }


def find_duplicate_edges(rels: List[RelRec]) -> List[Dict[str, Any]]:
    key_counts = Counter((r.subject_entity_id, r.object_entity_id, r.canonical_rel_name) for r in rels)
    dups = []
    for (sid, oid, pred), c in key_counts.items():
        if c > 1:
            dups.append({"subject_entity_id": sid, "object_entity_id": oid, "canonical_rel_name": pred, "count": c})
    dups.sort(key=lambda x: x["count"], reverse=True)
    return dups


# -------------------------
# Pretty printing (ASCII trees)
# -------------------------

def render_entity_tree(tree: Dict[str, Dict[str, List[str]]]) -> str:
    lines: List[str] = []
    groups = sorted(tree.keys(), key=lambda g: (-sum(len(v) for v in tree[g].values()), g.lower()))
    for g in groups:
        classes = tree[g]
        total = sum(len(ids) for ids in classes.values())
        lines.append(f"{g}  ({total} entities)")
        class_items = sorted(classes.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))
        for i, (cls, ids) in enumerate(class_items):
            branch = "└─" if i == len(class_items) - 1 else "├─"
            lines.append(f"  {branch} {cls}  ({len(ids)})")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_entity_tree_extended(tree: Dict[str, Dict[str, List[Tuple[str, str]]]]) -> str:
    lines: List[str] = []
    groups = sorted(tree.keys(), key=lambda g: (-sum(len(v) for v in tree[g].values()), g.lower()))
    for g in groups:
        classes = tree[g]
        total = sum(len(members) for members in classes.values())
        lines.append(f"{g}  ({total} entities)")
        class_items = sorted(classes.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))
        for ci, (cls, members) in enumerate(class_items):
            cls_branch = "└─" if ci == len(class_items) - 1 else "├─"
            lines.append(f"  {cls_branch} {cls}  ({len(members)})")
            mem_items = sorted(members, key=lambda x: ((x[1] or "").lower(), x[0]))
            for mi, (eid, ename) in enumerate(mem_items):
                mem_branch = "    └─" if mi == len(mem_items) - 1 else "    ├─"
                show_name = ename if ename else "<missing_entity_name>"
                lines.append(f"{mem_branch} {eid}: {show_name}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_relation_tree(tree: Dict[str, Dict[str, Dict[str, int]]]) -> str:
    lines: List[str] = []
    groups = sorted(tree.keys(), key=lambda g: g.lower())
    for g in groups:
        total = sum(cnt for cls in tree[g].values() for cnt in cls.values())
        lines.append(f"{g}  ({total} relations)")
        rel_classes = tree[g]
        cls_items = sorted(rel_classes.items(), key=lambda kv: (-sum(kv[1].values()), kv[0].lower()))
        for ci, (cls, preds) in enumerate(cls_items):
            cls_total = sum(preds.values())
            cls_branch = "└─" if ci == len(cls_items) - 1 else "├─"
            lines.append(f"  {cls_branch} {cls}  ({cls_total})")
            pred_items = sorted(preds.items(), key=lambda kv: (-kv[1], kv[0].lower()))
            for pi, (pred, cnt) in enumerate(pred_items):
                pred_branch = "└─" if pi == len(pred_items) - 1 else "├─"
                lines.append(f"      {pred_branch} {pred}  ({cnt})")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_relation_tree_extended(tree: Dict[str, Dict[str, Dict[str, Dict[str, int]]]]) -> str:
    lines: List[str] = []
    groups = sorted(tree.keys(), key=lambda g: g.lower())
    for g in groups:
        total = sum(cnt for cls in tree[g].values() for canon in cls.values() for cnt in canon.values())
        lines.append(f"{g}  ({total} relations)")
        rel_classes = tree[g]
        cls_items = sorted(rel_classes.items(),
                           key=lambda kv: (-sum(sum(raws.values()) for raws in kv[1].values()), kv[0].lower()))
        for ci, (cls, canon_map) in enumerate(cls_items):
            cls_total = sum(sum(raws.values()) for raws in canon_map.values())
            cls_branch = "└─" if ci == len(cls_items) - 1 else "├─"
            lines.append(f"  {cls_branch} {cls}  ({cls_total})")
            canon_items = sorted(canon_map.items(), key=lambda kv: (-sum(kv[1].values()), kv[0].lower()))
            for pi, (canon, raw_map) in enumerate(canon_items):
                canon_branch = "    └─" if pi == len(canon_items) - 1 else "    ├─"
                canon_count = sum(raw_map.values())
                lines.append(f"{canon_branch} {canon}  ({canon_count})")
                raw_items = sorted(raw_map.items(), key=lambda kv: (-kv[1], kv[0].lower()))
                for ri, (raw, cnt) in enumerate(raw_items):
                    raw_branch = "      └─" if ri == len(raw_items) - 1 else "      ├─"
                    lines.append(f"{raw_branch} {raw}  ({cnt})")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


# -------------------------
# Main
# -------------------------

# Candidate paths for entity files (relative to input_dir)
ENTITY_CANDIDATES = [
    "Classes/Cls_Res/Cls_Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
    "Relations/Rel Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
    "KG/nodes.csv",
    "Classes/entities_with_class.jsonl",
]

# Candidate paths for relation files (relative to input_dir)
RELATION_CANDIDATES = [
    "Relations/Rel Res_IterativeRuns/overall_summary/relations_resolved.jsonl",
    "KG/rels_fixed_no_raw.csv",
    "KG/relations_resolved.jsonl",
    "Relations/relations_resolved.jsonl",
]


def run_schema_extraction(input_dir: Path, output_dir: Path) -> bool:
    """
    Run schema extraction on a KG snapshot directory.

    Args:
        input_dir:  Path to KG snapshot (e.g., KGs_from_Essays/KG_Ont_19_film/)
                    Must contain Classes/, Relations/, KG/ subdirectories.
        output_dir: Path where schema artifacts will be written.

    Returns:
        True if successful, False otherwise.
    """
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[schema] Input dir:  {input_dir}")
    print(f"[schema] Output dir: {output_dir}")

    if not input_dir.exists():
        print(f"[schema] ERROR: Input directory does not exist: {input_dir}")
        return False

    # Find entity file
    ent_path = _first_existing_in(input_dir, ENTITY_CANDIDATES)
    rel_path = _first_existing_in(input_dir, RELATION_CANDIDATES)

    if ent_path is None:
        print("[schema] ERROR: Could not find entities file. Searched:")
        for c in ENTITY_CANDIDATES:
            print(f"  - {input_dir / c}")
        return False

    if rel_path is None:
        print("[schema] ERROR: Could not find relations file. Searched:")
        for c in RELATION_CANDIDATES:
            print(f"  - {input_dir / c}")
        return False

    print(f"[schema] Using entities:  {ent_path}")
    print(f"[schema] Using relations: {rel_path}")

    entities, ent_by_id = load_entities(ent_path)
    rels = load_relations(rel_path)

    print(f"[schema] Loaded {len(entities)} entities, {len(rels)} relations")

    ent_tree = build_entity_tree(entities)
    ent_tree_ext = build_entity_tree_extended(entities)
    rel_tree = build_relation_tree(rels)
    rel_tree_ext = build_relation_tree_extended(rels)

    domain_range = compute_domain_range(rels, ent_by_id)
    data_props = extract_data_properties(entities)
    dup_edges = find_duplicate_edges(rels)

    # Write all outputs
    _write_text(output_dir / "entity_schema_tree.txt", render_entity_tree(ent_tree))
    _write_text(output_dir / "relation_schema_tree.txt", render_relation_tree(rel_tree))
    _write_text(output_dir / "entity_schema_tree_extended.txt", render_entity_tree_extended(ent_tree_ext))
    _write_text(output_dir / "relation_schema_tree_extended.txt", render_relation_tree_extended(rel_tree_ext))
    _write_json(output_dir / "domain_range_by_canonical_rel.json", domain_range)
    _write_json(output_dir / "data_properties_schema.json", data_props)
    _write_json(output_dir / "duplicate_edges_report.json", dup_edges)

    # CSV for domain/range
    dr_csv = output_dir / "domain_range_by_canonical_rel.csv"
    with dr_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "canonical_rel_name", "count", "rel_cls_groups", "rel_classes",
            "domain_class_groups", "domain_classes", "range_class_groups",
            "range_classes", "example_pairs",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for pred, rec in sorted(domain_range.items(), key=lambda kv: (-kv[1]["count"], kv[0].lower())):
            w.writerow({
                "canonical_rel_name": pred,
                "count": rec["count"],
                "rel_cls_groups": json.dumps(rec["rel_cls_groups"], ensure_ascii=False),
                "rel_classes": json.dumps(rec["rel_classes"], ensure_ascii=False),
                "domain_class_groups": json.dumps(rec["domain_class_groups"], ensure_ascii=False),
                "domain_classes": json.dumps(rec["domain_classes"], ensure_ascii=False),
                "range_class_groups": json.dumps(rec["range_class_groups"], ensure_ascii=False),
                "range_classes": json.dumps(rec["range_classes"], ensure_ascii=False),
                "example_pairs": json.dumps(rec["example_pairs"], ensure_ascii=False),
            })

    print(f"\n[schema] ✅ Wrote all outputs to: {output_dir}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract schema from a TRACE-KG snapshot directory."
    )
    ap.add_argument(
        "--input-dir", required=True,
        help="Path to KG snapshot directory (contains Classes/, Relations/, KG/ etc.)"
    )
    ap.add_argument(
        "--output-dir", default=None,
        help="Path for schema output. Default: <input-dir>/Schema"
    )
    args, _ = ap.parse_known_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else input_dir / "Schema"

    ok = run_schema_extraction(input_dir, output_dir)
    if not ok:
        sys.exit(1)


# if __name__ == "__main__":
#     import sys
#     main()




#endregion#?   Schema Extraction


if __name__ == "__main__":
    import sys
    main()
