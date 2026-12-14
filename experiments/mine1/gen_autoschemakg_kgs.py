"""Generate AutoSchemaKG knowledge graphs for the MINE-1 benchmark essays.

Purpose:
    Build knowledge graphs with the AutoSchemaKG baseline (atlas_rag) for the same
    MINE-1 essays that TRACE-KG and the other baselines (KGGen, OpenIE, GraphRAG)
    are evaluated on, emitting output in the common baseline schema
    ({"entities": [...], "edges": [...], "relations": [[h, r, t], ...]}).

Inputs (files read):
    - The MINE-1 evaluation dataset JSON (essays/source texts) under the repo root.
    - The atlas_rag / AutoSchemaKG package, imported from
      ${TRACE_KG_ROOT}/Experiments/AutoSchemaKG.

Outputs (files written):
    - Per-essay AutoSchemaKG KG files plus an evaluation dataset JSON augmented
      with an "autoschemakg" key (mine_evaluation_dataset_with_autoschemakg.json).

External tools / baselines used:
    - AutoSchemaKG (atlas_rag) for triple extraction.
    - OpenAI API (requires OPENAI_API_KEY) as the extraction LLM.

Environment:
    Set TRACE_KG_ROOT to the TRACE-KG repo root (defaults to the current directory).
"""
#region:#?     AutoSchemaKG KG generation

#!/usr/bin/env python3
"""
AutoSchemaKG KG Generation for MINE-1 Evaluation
=================================================

This script generates knowledge graphs using AutoSchemaKG for the same essays
that TRACE KG and other baselines (KGGen, OpenIE, GraphRAG) were evaluated on.

It produces output in the same format as the other baselines:
  {
    "entities": ["ent1", "ent2", ...],
    "edges": ["rel1", "rel2", ...],
    "relations": [["head", "relation", "tail"], ...]
  }

The results are injected into the evaluation dataset JSON under the key
"autoschemakg" so that TKG_Experiment_1.py can evaluate it alongside
the existing 4 methods.

Usage:
  1. Install atlas-rag:  pip install -e Experiments/AutoSchemaKG
  2. Set OPENAI_API_KEY in your environment (or edit the client setup below)
  3. Run:  python AutoSchemaKG_Generate_KGs_for_MINE1.py
"""

import os
import sys
import json
import re
import time
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from copy import deepcopy

# ---------------------------------------------------------------------------
# Add AutoSchemaKG to path so we can import atlas_rag
# ---------------------------------------------------------------------------
# REPO_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("TRACE_KG_ROOT", ".")).resolve()
AUTOSCHEMAKG_ROOT = REPO_ROOT / "Experiments" / "AutoSchemaKG"
sys.path.insert(0, str(AUTOSCHEMAKG_ROOT))

# ---------------------------------------------------------------------------
# AutoSchemaKG imports
# ---------------------------------------------------------------------------
from atlas_rag.kg_construction.triple_extraction import KnowledgeGraphExtractor
from atlas_rag.kg_construction.triple_config import ProcessingConfig
from atlas_rag.llm_generator import LLMGenerator
from atlas_rag.llm_generator.prompt.triple_extraction_prompt import TRIPLE_INSTRUCTIONS
from atlas_rag.llm_generator.format.validate_json_schema import ATLAS_SCHEMA


from openai import OpenAI

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# LLM Config — using OpenAI API (same model family as TRACE KG for fairness)
# You can swap to a local model or vLLM server by changing client + model_name
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL_NAME = "gpt-5.1" #"gpt-4o-mini"  # Cost-effective; change to "gpt-4o" or others as needed

# Paths
DATASET_JSON_PATH    = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset.json"
OUTPUT_DATASET_PATH  = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json"
OUTPUT_KGS_DIR       = REPO_ROOT / "Experiments/MYNE/Ex1/AutoSchemaKG_KGs"

# AutoSchemaKG extraction parameters
BATCH_SIZE_TRIPLE  = 3
MAX_NEW_TOKENS     = 2048
MAX_WORKERS        = 3

# Which essay IDs to process (None = all that exist in the evaluation dataset)
ESSAY_IDS: Optional[List[int]] =  None  # e.g., [1, 2] for testing


# ---------------------------------------------------------------------------
# HELPER: Convert essays JSON → AutoSchemaKG JSONL format
# ---------------------------------------------------------------------------


def essays_to_autoschemakg_jsonl(
    dataset: List[Dict[str, Any]],
    essay_id: int,
    output_dir: Path,
) -> Path:
    """
    Write a single essay as a JSONL file that AutoSchemaKG can read.
    Looks up the essay by its "id" field in the dataset (mine_evaluation_dataset.json).
    """
    data_dir = output_dir / f"essay_{essay_id:03d}_input"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Find the essay by "id" field (NOT by list position)
    essay = None
    for item in dataset:
        if int(item.get("id", -1)) == essay_id:
            essay = item
            break
    if essay is None:
        raise ValueError(f"Essay ID {essay_id} not found in dataset")

    text = essay.get("essay_content", "")       # <-- was "text", now "essay_content"
    title = essay.get("essay_topic", f"Essay_{essay_id}")  # <-- was "title", now "essay_topic"

    # Clean up text: remove markdown-style backtick wrappers
    text = text.strip()
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    # Write JSONL file
    jsonl_path = data_dir / f"essay_{essay_id:03d}.jsonl"
    record = {
        "id": str(essay_id),
        "text": text,
        "metadata": {"lang": "en"}
    }
    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return data_dir


# ---------------------------------------------------------------------------
# HELPER: Run AutoSchemaKG extraction on a single essay
# ---------------------------------------------------------------------------

def run_autoschemakg_extraction(
    client: OpenAI,
    model_name: str,
    data_dir: Path,
    output_dir: Path,
    essay_id: int,
) -> Dict[str, Any]:
    """
    Run AutoSchemaKG triple extraction for one essay.

    Returns a dict with:
      {
        "entities": [...],
        "edges": [...],
        "relations": [[head, rel, tail], ...],
        "raw_triples": [...]  # original AutoSchemaKG output for debugging
      }
    """
    keyword = f"essay_{essay_id:03d}"
    out_dir = str(output_dir / keyword)

    triple_generator = LLMGenerator(client=client, model_name=model_name)

    kg_extraction_config = ProcessingConfig(
        model_path=model_name,
        data_directory=str(data_dir),
        filename_pattern=keyword,
        batch_size_triple=BATCH_SIZE_TRIPLE,
        batch_size_concept=16,
        output_directory=out_dir,
        max_new_tokens=MAX_NEW_TOKENS,
        max_workers=MAX_WORKERS,
        remove_doc_spaces=True,
        include_concept=False,   # We only need entity-relation triples for MINE-1
        allow_empty=True,
        chunk_size=8192,         # Large enough for single essays
        chunk_overlap=0,
    )

    kg_extractor = KnowledgeGraphExtractor(
        model=triple_generator,
        config=kg_extraction_config,
    )

    # Step 1: Extract entity & event triples (calls LLM)
    print(f"    [AutoSchemaKG] Running triple extraction for essay {essay_id}...")
    kg_extractor.run_extraction()

    # Step 2: Convert JSON output to CSV
    print(f"    [AutoSchemaKG] Converting JSON → CSV...")
    kg_extractor.convert_json_to_csv()

    # Now parse the generated triples from the output JSON files
    triples = _collect_triples_from_output(out_dir, keyword)

    # Convert to the standard format used by kggen/openie/graphrag
    return _triples_to_baseline_format(triples)


def _collect_triples_from_output(
    output_dir: str,
    keyword: str,
) -> List[Dict[str, str]]:
    """
    Read the generated JSON/JSONL files from AutoSchemaKG output
    and collect all entity-relation triples.
    """
    triples = []
    gen_dir = Path(output_dir)

    # AutoSchemaKG writes JSONL files in the output directory
    jsonl_files = list(gen_dir.glob("*.jsonl")) + list(gen_dir.glob("*.json"))

    for jf in jsonl_files:
        with open(jf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # AutoSchemaKG stores triples under "entity_relation_dict"
                er_dict = data.get("entity_relation_dict", [])
                if isinstance(er_dict, list):
                    for triple in er_dict:
                        if isinstance(triple, dict):
                            head = triple.get("Head", "").strip()
                            rel = triple.get("Relation", "").strip()
                            tail = triple.get("Tail", "").strip()
                            if head and rel and tail:
                                triples.append({
                                    "Head": head,
                                    "Relation": rel,
                                    "Tail": tail,
                                })

                # Also grab event-entity relations if present
                ee_dict = data.get("event_entity_dict", [])
                if isinstance(ee_dict, list):
                    for item in ee_dict:
                        if isinstance(item, dict):
                            event = item.get("Event", "").strip()
                            entities = item.get("Entity", [])
                            if event and entities:
                                for ent in entities:
                                    ent = str(ent).strip()
                                    if ent:
                                        triples.append({
                                            "Head": event,
                                            "Relation": "is participated by",
                                            "Tail": ent,
                                        })

                # Event-relation triples
                evr_dict = data.get("event_relation_dict", [])
                if isinstance(evr_dict, list):
                    for triple in evr_dict:
                        if isinstance(triple, dict):
                            head = triple.get("Head", "").strip()
                            rel = triple.get("Relation", "").strip()
                            tail = triple.get("Tail", "").strip()
                            if head and rel and tail:
                                triples.append({
                                    "Head": head,
                                    "Relation": rel,
                                    "Tail": tail,
                                })

    return triples


def _triples_to_baseline_format(
    triples: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Convert AutoSchemaKG triples to the same dict format as kggen/openie/graphrag:
      {
        "entities": [sorted unique entity names],
        "edges": [sorted unique relation names],
        "relations": [[head, relation, tail], ...]
      }
    """
    entities: Set[str] = set()
    edges: Set[str] = set()
    relations: List[List[str]] = []

    seen_triples: Set[Tuple[str, str, str]] = set()

    for t in triples:
        head = t["Head"]
        rel = t["Relation"]
        tail = t["Tail"]

        # Normalize: lowercase for entity/edge dedup (keep original case in relations list)
        head_lower = head.lower()
        rel_lower = rel.lower()
        tail_lower = tail.lower()

        triple_key = (head_lower, rel_lower, tail_lower)
        if triple_key in seen_triples:
            continue
        seen_triples.add(triple_key)

        entities.add(head_lower)
        entities.add(tail_lower)
        edges.add(rel_lower)
        relations.append([head_lower, rel_lower, tail_lower])

    return {
        "entities": sorted(entities),
        "edges": sorted(edges),
        "relations": relations,
        "raw_triple_count": len(triples),
        "deduped_triple_count": len(relations),
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("AutoSchemaKG KG Generation for MINE-1 Evaluation")
    print("=" * 70)



    # Load evaluation dataset (contains essay text + KG data for other methods)
    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} evaluation items from {DATASET_JSON_PATH.name}")


    # Build map: dataset_id → index in dataset list
    id_to_idx = {}
    for idx, item in enumerate(dataset):
        did = item.get("id")
        if did is not None:
            id_to_idx[int(did)] = idx




    # 3. Setup OpenAI client
    print(f"\n[3] Setting up LLM client: model={MODEL_NAME}")
    if not OPENAI_API_KEY:
        print("    WARNING: OPENAI_API_KEY not set. Make sure it's in your environment.")
    client = OpenAI(api_key=OPENAI_API_KEY)

    # 4. Create output directories
    OUTPUT_KGS_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Process each essay
    print(f"\n[4] Starting AutoSchemaKG extraction...")
    print("-" * 70)

    results_summary = []
    enriched_dataset = deepcopy(dataset)

    for i, essay_id in enumerate(target_ids):
        print(f"\n>>> Essay {essay_id}  ({i+1}/{len(target_ids)})")

        if essay_id not in id_to_idx:
            print(f"    SKIP: essay_id={essay_id} not found in evaluation dataset.")
            continue

        # if essay_id > len(essays):
        #     print(f"    SKIP: essay_id={essay_id} exceeds essays list length ({len(essays)}).")
        #     continue

        t0 = time.time()

        try:
            # a) Prepare input data
            # data_dir = essays_to_autoschemakg_jsonl(essays, essay_id, OUTPUT_KGS_DIR)
            data_dir = essays_to_autoschemakg_jsonl(dataset, essay_id, OUTPUT_KGS_DIR)

            # b) Run extraction
            kg_result = run_autoschemakg_extraction(
                client=client,
                model_name=MODEL_NAME,
                data_dir=data_dir,
                output_dir=OUTPUT_KGS_DIR,
                essay_id=essay_id,
            )

            elapsed = time.time() - t0
            print(f"    ✓ Done in {elapsed:.1f}s — "
                  f"{len(kg_result['entities'])} entities, "
                  f"{len(kg_result['edges'])} edge types, "
                  f"{len(kg_result['relations'])} triples")

            # c) Inject into dataset
            ds_idx = id_to_idx[essay_id]
            enriched_dataset[ds_idx]["autoschemakg"] = kg_result

            results_summary.append({
                "essay_id": essay_id,
                "status": "ok",
                "entities": len(kg_result["entities"]),
                "edges": len(kg_result["edges"]),
                "relations": len(kg_result["relations"]),
                "seconds": round(elapsed, 1),
            })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"    ✗ FAILED after {elapsed:.1f}s: {e}")
            import traceback
            traceback.print_exc()

            results_summary.append({
                "essay_id": essay_id,
                "status": "failed",
                "error": str(e),
                "seconds": round(elapsed, 1),
            })

    # 6. Save enriched dataset
    print(f"\n\n[5] Saving enriched dataset → {OUTPUT_DATASET_PATH}")
    with open(OUTPUT_DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_dataset, f, ensure_ascii=False, indent=2)
    print("    Done.")

    # 7. Save per-essay KG results as standalone JSON
    standalone_kgs_path = OUTPUT_KGS_DIR / "all_autoschemakg_results.json"
    standalone = {}
    for item in enriched_dataset:
        if "autoschemakg" in item:
            standalone[item["id"]] = item["autoschemakg"]
    with open(standalone_kgs_path, "w", encoding="utf-8") as f:
        json.dump(standalone, f, ensure_ascii=False, indent=2)
    print(f"    Standalone KGs saved → {standalone_kgs_path}")

    # 8. Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    ok_count = sum(1 for r in results_summary if r["status"] == "ok")
    fail_count = sum(1 for r in results_summary if r["status"] == "failed")
    print(f"  Processed: {len(results_summary)}  |  OK: {ok_count}  |  Failed: {fail_count}")

    if results_summary:
        print(f"\n  {'ID':>4}  {'Status':>8}  {'Entities':>10}  {'Edges':>8}  {'Triples':>10}  {'Time(s)':>8}")
        print(f"  {'-'*4}  {'-'*8}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*8}")
        for r in results_summary:
            if r["status"] == "ok":
                print(f"  {r['essay_id']:>4}  {'OK':>8}  {r['entities']:>10}  {r['edges']:>8}  {r['relations']:>10}  {r['seconds']:>8.1f}")
            else:
                print(f"  {r['essay_id']:>4}  {'FAIL':>8}  {'—':>10}  {'—':>8}  {'—':>10}  {r['seconds']:>8.1f}")

    print(f"\n  Output dataset: {OUTPUT_DATASET_PATH}")
    print(f"  Standalone KGs: {standalone_kgs_path}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════
# AutoSchemaKG — KG Generation for MINE-1 Experiment
# ═══════════════════════════════════════════════════════════════════════
#
# This cell generates KGs using AutoSchemaKG for the same essays that
# TRACE KG and other baselines (KGGen, OpenIE, GraphRAG) were evaluated on.
#
# PREREQUISITES:
#   pip install -e Experiments/AutoSchemaKG
#   export OPENAI_API_KEY="your-key"    (or set it in the cell below)
#
# Run from the TRACE-KG repo root.
# ═══════════════════════════════════════════════════════════════════════

import os, sys, json, re, time, shutil
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from copy import deepcopy

# ──────────────────────────────────────────────────────────────────────
# 0.  Add AutoSchemaKG to sys.path
# ──────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(".").resolve()            # <-- adjust if your CWD differs
AUTOSCHEMAKG_ROOT = REPO_ROOT / "Experiments" / "AutoSchemaKG"
if str(AUTOSCHEMAKG_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOSCHEMAKG_ROOT))

from atlas_rag.kg_construction.triple_extraction import KnowledgeGraphExtractor
from atlas_rag.kg_construction.triple_config import ProcessingConfig
from atlas_rag.llm_generator import LLMGenerator
from openai import OpenAI

# ──────────────────────────────────────────────────────────────────────
# 1.  CONFIG  — edit these as needed
# ──────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL_NAME     =  "gpt-4o-mini" #"gpt-5.1" #"gpt-4o-mini"     # cost-effective; swap to "gpt-4o" etc.

DATASET_JSON_PATH   = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset.json"
OUTPUT_DATASET_PATH = REPO_ROOT / "Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json"
OUTPUT_KGS_DIR      = REPO_ROOT / "Experiments/MYNE/Ex1/AutoSchemaKG_KGs"

# Which essay IDs to process (None = all that are in evaluation dataset)

ESSAY_IDS: Optional[List[int]] = [4,6,14,28,30,33,44,46,68,70,76,82] # [ 1, 2,10,15,24,47,52,53,64,88,91] #, 10, 15, 24, 47, 52, 53, 64, 67, 88, 91] #None      # e.g., [1, 2, 3] for a quick test

# ──────────────────────────────────────────────────────────────────────
# 2.  HELPERS
# ──────────────────────────────────────────────────────────────────────

def _clean_essay_text(text: str) -> str:
    """Strip backtick wrappers that some essays have."""
    text = text.strip()
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _write_essay_as_jsonl(dataset: list, essay_id: int, out_dir: Path) -> Path:
    """
    Write one essay as a JSONL file that AutoSchemaKG's load_dataset() can read.
    Looks up the essay by its "id" field in the dataset (mine_evaluation_dataset.json).
    Returns the *directory* path (= data_directory for ProcessingConfig).
    """
    data_dir = out_dir / f"input_{essay_id:03d}"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Find essay by "id" field, NOT by list position
    essay = None
    for item in dataset:
        if int(item.get("id", -1)) == essay_id:
            essay = item
            break
    if essay is None:
        raise ValueError(f"Essay ID {essay_id} not found in dataset")

    text = _clean_essay_text(essay.get("essay_content", ""))  # was "text"
    record = {
        "id": str(essay_id),
        "text": text,
        "metadata": {"lang": "en"},
    }
    jsonl_path = data_dir / f"essay_{essay_id:03d}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return data_dir



def _collect_triples_from_extraction_dir(extraction_dir: str) -> List[Dict[str, str]]:
    """
    Read every JSONL/JSON file under <extraction_dir>/kg_extraction/
    and collect (Head, Relation, Tail) triples from all three dict types.
    """
    triples: List[Dict[str, str]] = []
    kg_dir = Path(extraction_dir) / "kg_extraction"
    if not kg_dir.exists():
        return triples

    for fpath in sorted(kg_dir.glob("*")):
        if not (fpath.suffix in (".json", ".jsonl") or fpath.name.endswith(".json")):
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

                # (a) entity_relation_dict  →  [{Head, Relation, Tail}, ...]
                for t in data.get("entity_relation_dict", []) or []:
                    if isinstance(t, dict):
                        h, r, tl = t.get("Head",""), t.get("Relation",""), t.get("Tail","")
                        if h and r and tl:
                            triples.append({"Head": h.strip(), "Relation": r.strip(), "Tail": tl.strip()})

                # (b) event_relation_dict  →  [{Head, Relation, Tail}, ...]
                for t in data.get("event_relation_dict", []) or []:
                    if isinstance(t, dict):
                        h, r, tl = t.get("Head",""), t.get("Relation",""), t.get("Tail","")
                        if h and r and tl:
                            triples.append({"Head": h.strip(), "Relation": r.strip(), "Tail": tl.strip()})

                # (c) event_entity_dict  →  [{Event, Entity: [...]}, ...]
                for item in data.get("event_entity_dict", []) or []:
                    if isinstance(item, dict):
                        event = (item.get("Event") or "").strip()
                        entities = item.get("Entity", [])
                        if event and isinstance(entities, list):
                            for ent in entities:
                                if isinstance(ent, str) and ent.strip():
                                    triples.append({
                                        "Head": event,
                                        "Relation": "is participated by",
                                        "Tail": ent.strip(),
                                    })
    return triples


def _triples_to_baseline_format(triples: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Convert AutoSchemaKG triples to the same dict format used by
    kggen / openie / graphrag in mine_evaluation_dataset.json:
        {"entities": [...], "edges": [...], "relations": [[h, r, t], ...]}
    """
    entities: Set[str] = set()
    edges: Set[str] = set()
    relations: List[List[str]] = []
    seen: Set[Tuple[str, str, str]] = set()

    for t in triples:
        h = t["Head"].lower()
        r = t["Relation"].lower()
        tl = t["Tail"].lower()
        key = (h, r, tl)
        if key in seen:
            continue
        seen.add(key)
        entities.add(h)
        entities.add(tl)
        edges.add(r)
        relations.append([h, r, tl])

    return {
        "entities": sorted(entities),
        "edges": sorted(edges),
        "relations": relations,
    }










# ──────────────────────────────────────────────────────────────────────
# 3.  RUN  AutoSchemaKG extraction for each essay
# ──────────────────────────────────────────────────────────────────────

def run_autoschemakg_for_mine1():
    print("=" * 70)
    print("AutoSchemaKG  ·  KG Generation for MINE-1")
    print("=" * 70)

    
    
    # Load evaluation dataset (contains essay text + KG data for other methods)
    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} evaluation items from {DATASET_JSON_PATH.name}")





    id_to_idx = {int(item["id"]): idx for idx, item in enumerate(dataset)}
    target_ids = ESSAY_IDS if ESSAY_IDS else sorted(id_to_idx.keys())
    print(f"Will process {len(target_ids)} essay(s)\n")

    # OpenAI client
    client = OpenAI(api_key=OPENAI_API_KEY)
    triple_generator = LLMGenerator(client=client, model_name=MODEL_NAME)

    OUTPUT_KGS_DIR.mkdir(parents=True, exist_ok=True)
    enriched_dataset = deepcopy(dataset)
    summary = []

    for i, eid in enumerate(target_ids):
        print(f"──── Essay {eid}  ({i+1}/{len(target_ids)}) ", end="", flush=True)
        
        if eid not in id_to_idx:
            print("SKIP (not found in evaluation dataset)")
            continue
        
        
        t0 = time.time()
        keyword = f"essay_{eid:03d}"
        try:
            # a) write essay as JSONL
            data_dir = _write_essay_as_jsonl(dataset, eid, OUTPUT_KGS_DIR)
            out_dir  = str(OUTPUT_KGS_DIR / keyword)

            # b) configure AutoSchemaKG
            cfg = ProcessingConfig(
                model_path=MODEL_NAME,
                data_directory=str(data_dir),
                filename_pattern=keyword,
                batch_size_triple=1,        # one essay at a time
                batch_size_concept=16,
                output_directory=out_dir,
                max_new_tokens=2048,
                max_workers=3,
                remove_doc_spaces=True,
                include_concept=False,      # only need entity-relation triples
                allow_empty=True,
                chunk_size=16384,           # large enough for single essay
                chunk_overlap=0,
            )
            kg_extractor = KnowledgeGraphExtractor(model=triple_generator, config=cfg)

            # c) extract
            kg_extractor.run_extraction()

            # d) collect triples from raw JSON output
            triples = _collect_triples_from_extraction_dir(out_dir)
            result  = _triples_to_baseline_format(triples)

            elapsed = time.time() - t0
            print(f"✓  {len(result['entities'])} ents, "
                  f"{len(result['edges'])} edge types, "
                  f"{len(result['relations'])} triples  ({elapsed:.1f}s)")

            # e) inject into dataset
            enriched_dataset[id_to_idx[eid]]["autoschemakg"] = result
            summary.append({"id": eid, "ok": True, "ent": len(result["entities"]),
                            "rel": len(result["relations"]), "sec": round(elapsed, 1)})

        except Exception as exc:
            elapsed = time.time() - t0
            print(f"✗  FAILED  ({elapsed:.1f}s)  —  {exc}")
            import traceback; traceback.print_exc()
            summary.append({"id": eid, "ok": False, "sec": round(elapsed, 1)})

    # ── Save outputs ──
    with open(OUTPUT_DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_dataset, f, ensure_ascii=False, indent=2)
    print(f"\n✅  Enriched dataset saved → {OUTPUT_DATASET_PATH}")

    standalone = {item["id"]: item["autoschemakg"]
                  for item in enriched_dataset if "autoschemakg" in item}
    standalone_path = OUTPUT_KGS_DIR / "all_autoschemakg_results.json"
    with open(standalone_path, "w", encoding="utf-8") as f:
        json.dump(standalone, f, ensure_ascii=False, indent=2)
    print(f"✅  Standalone KGs saved  → {standalone_path}")

    # ── Summary table ──
    print(f"\n{'ID':>4}  {'Status':>6}  {'Entities':>8}  {'Triples':>8}  {'Time':>6}")
    print("-" * 42)
    for s in summary:
        if s["ok"]:
            print(f"{s['id']:>4}  {'OK':>6}  {s['ent']:>8}  {s['rel']:>8}  {s['sec']:>5.1f}s")
        else:
            print(f"{s['id']:>4}  {'FAIL':>6}  {'—':>8}  {'—':>8}  {s['sec']:>5.1f}s")
    print("=" * 70)


# ──────────────────────────────────────────────────────────────────────
# 4.  RUN IT
# ──────────────────────────────────────────────────────────────────────
run_autoschemakg_for_mine1()



#endregion#?   AutoSchemaKG KG generation
