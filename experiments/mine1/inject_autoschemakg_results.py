"""Inject on-disk AutoSchemaKG knowledge graphs into the MINE-1 dataset JSON.

Purpose:
    Load the AutoSchemaKG KGs generated on disk (per essay) and inject them into
    the MINE-1 evaluation dataset JSON under the "autoschemakg" key, so the main
    evaluation can score AutoSchemaKG alongside the other methods.

Inputs (files read):
    - On-disk AutoSchemaKG KG output files produced by gen_autoschemakg_kgs.py.
    - The MINE-1 evaluation dataset JSON under the repo root.

Outputs (files written):
    - The evaluation dataset JSON updated in place / written out with the
      "autoschemakg" field populated for each essay.

External tools / baselines used:
    - AutoSchemaKG (results consumed from disk; no LLM calls here).

Environment:
    Set TRACE_KG_ROOT to the TRACE-KG repo root (defaults to the current directory).
"""
#region:#?   inject 


"""
Inject already-generated AutoSchemaKG results into the enriched dataset JSON.
Run this if the KG files exist on disk but are missing from the dataset JSON.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple
from copy import deepcopy

REPO_ROOT = Path(".").resolve()
DATASET_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_fixed.json"
OUTPUT_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json"
KGS_DIR = REPO_ROOT / "Experiments/MYNE/Ex1/AutoSchemaKG_KGs"

ESSAY_IDS =   [4,6,14,28,30,33,44,46,68,70,76,82]  # [1, 2, 10, 15, 24, 47, 52, 53, 67, 88, 91]


def collect_triples(extraction_dir: Path) -> List[Dict[str, str]]:
    triples = []
    kg_dir = extraction_dir / "kg_extraction"
    if not kg_dir.exists():
        return triples

    for fpath in sorted(kg_dir.glob("*")):
        if fpath.suffix not in (".json", ".jsonl"):
            continue
        with open(fpath, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                for t in data.get("entity_relation_dict", []) or []:
                    if isinstance(t, dict):
                        h, r, tl = t.get("Head", ""), t.get("Relation", ""), t.get("Tail", "")
                        if h and r and tl:
                            triples.append({"Head": h.strip(), "Relation": r.strip(), "Tail": tl.strip()})

                for t in data.get("event_relation_dict", []) or []:
                    if isinstance(t, dict):
                        h, r, tl = t.get("Head", ""), t.get("Relation", ""), t.get("Tail", "")
                        if h and r and tl:
                            triples.append({"Head": h.strip(), "Relation": r.strip(), "Tail": tl.strip()})

                for item in data.get("event_entity_dict", []) or []:
                    if isinstance(item, dict):
                        event = (item.get("Event") or "").strip()
                        entities = item.get("Entity", [])
                        if event and isinstance(entities, list):
                            for ent in entities:
                                if isinstance(ent, str) and ent.strip():
                                    triples.append({"Head": event, "Relation": "is participated by", "Tail": ent.strip()})
    return triples


def triples_to_format(triples: List[Dict[str, str]]) -> Dict[str, Any]:
    entities: Set[str] = set()
    edges: Set[str] = set()
    relations: List[List[str]] = []
    seen: Set[Tuple[str, str, str]] = set()

    for t in triples:
        h, r, tl = t["Head"].lower(), t["Relation"].lower(), t["Tail"].lower()
        key = (h, r, tl)
        if key in seen:
            continue
        seen.add(key)
        entities.add(h)
        entities.add(tl)
        edges.add(r)
        relations.append([h, r, tl])

    return {"entities": sorted(entities), "edges": sorted(edges), "relations": relations}


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    id_to_idx = {int(item["id"]): idx for idx, item in enumerate(dataset)}
    enriched = deepcopy(dataset)

    for eid in ESSAY_IDS:
        essay_dir = KGS_DIR / f"essay_{eid:03d}"
        if not essay_dir.exists():
            print(f"  essay_id={eid}: folder {essay_dir} not found, SKIPPING")
            continue

        triples = collect_triples(essay_dir)
        if not triples:
            print(f"  essay_id={eid}: no triples found, SKIPPING")
            continue

        result = triples_to_format(triples)
        idx = id_to_idx.get(eid)
        if idx is None:
            print(f"  essay_id={eid}: not in dataset, SKIPPING")
            continue

        enriched[idx]["autoschemakg"] = result
        print(f"  essay_id={eid}: ✓ {len(result['entities'])} entities, {len(result['relations'])} triples")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()


#endregion#? inject
