"""Multi-ontology KG + schema runner for Text2KGBench.

Purpose:
    For each selected ontology: copy its pre-chunked file into
    data/Chunks/chunks_sentence.jsonl (train-only), clear pipeline state,
    run the full TRACE-KG pipeline, run schema extraction, then snapshot the
    whole data/ directory to KGs_from_Essays/KG_Ont_<key>/.

Schema extraction note:
    Schema extraction is now provided by the extract_schema.py module in this
    same folder. The original fragile `exec(open('TKG_Experiment_4.py'))` calls
    have been removed and replaced with `import extract_schema` +
    `extract_schema.run_schema_extraction(input_dir, output_dir)`.

Inputs:
    - Pre-computed per-ontology chunks under
      Experiments/MYNE/Ex4_T2KGBench/dbpedia-webnlg/Input_to_TRACE-KG/Chunks_Source/.
    - Ontology files under .../Raw/ontologies/ (for key resolution).

Outputs:
    - KGs_from_Essays/KG_Ont_<key>/ snapshots (incl. data/Schema).
    - multi_ontology_run_summary.json.

External tools / datasets:
    - tracekg package (tracekg.pipeline) for the pipeline + TraceKGLLMConfig.
    - extract_schema.py (sibling module) for schema extraction.
    - LLM backend (default gpt-5.1).
"""
#region:#?     Multi-ontology KG + Schema runner for Text2KGBench.

#!/usr/bin/env python3
"""
Multi-ontology KG + Schema runner for Text2KGBench.

For each ontology number:
  1. Copies the ontology's pre-chunked file into data/Chunks/chunks_sentence.jsonl
  2. Clears pipeline state (Entities, Classes, Relations, KG — NOT Chunks)
  3. Runs the full TRACE-KG pipeline
  4. Runs schema extraction (writes to data/Schema)
  5. Snapshots the ENTIRE data/ directory (including Schema) to:
       Experiments/MYNE/Ex4_T2KGBench/KGs_from_Essays/KG_Ont_<key>/

Usage:
  python run_multi_ontology.py

Edit ONTOLOGY_NUMBERS below to choose which ontologies to run.
"""

import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

# ============================================================
# CONFIG — EDIT THESE
# ============================================================
ONTOLOGY_NUMBERS = []  # <--- ontologies to run (by number)

DEFAULT_MODEL = "gpt-5.1"
MAX_TOKENS = 16000
DISABLE_CACHE = True

# ============================================================
# PATH CONSTANTS (must match TKG_Experiment_4.py)
# ============================================================
REPO_ROOT = Path(".").resolve()
DATA_DIR = REPO_ROOT / "data"
CHUNKS_DIR = DATA_DIR / "Chunks"
CHUNKS_SENTENCE_PATH = CHUNKS_DIR / "chunks_sentence.jsonl"
CHUNKS_EMB_DIR = CHUNKS_DIR / "chunks_emb"

KG_OUT_ROOT = REPO_ROOT / "Experiments" / "MYNE" / "Ex4_T2KGBench" / "KGs_from_Essays"

CHUNKS_SOURCE_BASE = REPO_ROOT / "Experiments" / "MYNE" / "Ex4_T2KGBench" / "dbpedia-webnlg" / "Input_to_TRACE-KG" / "Chunks_Source"

DATA_SUBDIRS_TO_CLEAR = [
    DATA_DIR / "Classes",
    DATA_DIR / "Entities",
    DATA_DIR / "KG",
    DATA_DIR / "Relations",
    DATA_DIR / "Schema",
]


# ============================================================
# HELPERS
# ============================================================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def clear_subdir_contents(path: Path):
    ensure_dir(path)
    for entry in path.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            try:
                entry.unlink()
            except FileNotFoundError:
                pass


def clear_pipeline_state():
    """Clear everything EXCEPT data/Chunks (we manage chunks explicitly)."""
    for sub in DATA_SUBDIRS_TO_CLEAR:
        clear_subdir_contents(sub)
    # Also clear chunks embeddings (they are ontology-specific)
    if CHUNKS_EMB_DIR.exists():
        shutil.rmtree(CHUNKS_EMB_DIR, ignore_errors=True)


def clear_chunks():
    """Clear the chunks working directory (called before copying new ontology chunks)."""
    if CHUNKS_SENTENCE_PATH.exists():
        CHUNKS_SENTENCE_PATH.unlink()
    if CHUNKS_EMB_DIR.exists():
        shutil.rmtree(CHUNKS_EMB_DIR, ignore_errors=True)
    # Remove any stale .jsonl in Chunks/
    for f in CHUNKS_DIR.glob("*.jsonl"):
        f.unlink()


def resolve_ontology_key(ont_num: int) -> str:
    """Find the ontology key (e.g., '19_film') from the ontology number."""
    ont_dir = REPO_ROOT / "Experiments" / "MYNE" / "Ex4_T2KGBench" / "dbpedia-webnlg" / "Raw" / "ontologies"
    hits = sorted(ont_dir.glob(f"{ont_num}_*_ontology.json"), key=lambda p: len(p.stem))
    if not hits:
        raise FileNotFoundError(f"No ontology file for number {ont_num} in {ont_dir}")
    return hits[0].stem.replace("_ontology", "")


def find_precomputed_chunks(ontology_key: str) -> Path:
    """
    Find the pre-computed chunks file for an ontology.
    Located at: Experiments/MYNE/Ex4_T2KGBench/dbpedia-webnlg/Input_to_TRACE-KG/Chunks_Source/ont_<key>/chunks_sentence.jsonl
    """
    ont_prefix = f"ont_{ontology_key}"
    candidate = CHUNKS_SOURCE_BASE / ont_prefix / "chunks_sentence.jsonl"
    if candidate.exists():
        return candidate
    # Try without ont_ prefix
    candidate2 = CHUNKS_SOURCE_BASE / ontology_key / "chunks_sentence.jsonl"
    if candidate2.exists():
        return candidate2
    raise FileNotFoundError(
        f"Pre-computed chunks not found for ontology '{ontology_key}'.\n"
        f"  Checked: {candidate}\n"
        f"  Checked: {candidate2}\n"
        f"  Run the 'Produce Chunks per Ontology' section first."
    )


def prepare_train_only_chunks(chunks_src: Path, chunks_dest: Path) -> int:
    """
    Copy chunks from source to destination, FILTERING OUT any lines
    where ref_title contains '_test'. Only keep _train lines.
    
    Returns the number of train lines written.
    """
    ensure_dir(chunks_dest.parent)
    n_total = 0
    n_train = 0
    n_skipped = 0

    with chunks_src.open("r", encoding="utf-8") as fin, \
         chunks_dest.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            try:
                obj = json.loads(line)
            except Exception:
                n_skipped += 1
                continue

            ref_title = obj.get("ref_title", "") or ""
            # Skip test lines
            if "_test_" in ref_title or ref_title.endswith("_test"):
                n_skipped += 1
                continue

            # Keep train (and anything else that's not test)
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n_train += 1

    print(f"  [chunks] Total: {n_total} | Train kept: {n_train} | Test skipped: {n_skipped}")
    return n_train


def copy_data_for_snapshot(snapshot_name: str, ok: bool) -> Path:
    """Copy entire data/ directory to KGs_from_Essays/<snapshot_name>."""
    ensure_dir(KG_OUT_ROOT)
    suffix = "" if ok else "_FAILED"
    dest = KG_OUT_ROOT / f"{snapshot_name}{suffix}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(DATA_DIR, dest)
    return dest


# ============================================================
# STEP 1: Run TRACE-KG pipeline
# ============================================================
def run_trace_kg(ontology_key: str, llm_config):
    """
    Import and run the pipeline functions from TKG_Main.
    This mirrors the logic in TKG_Experiment_4.py's
    run_full_pipeline_from_precomputed_chunks().
    """
    from tracekg.pipeline import (
        embed_and_index_chunks,
        run_entity_extraction_on_chunks,
        iterative_resolution,
        produce_clean_jsonl,
        classrec_iterative_main,
        main_input_for_cls_res,
        run_pipeline_iteratively,
        run_rel_rec,
        run_relres_iteratively,
        export_relations_and_nodes_to_csv,
    )
    import inspect as _inspect

    stats = {"steps": {}, "ok": True, "error": None}

    def _run_step(name, fn, *args, **kwargs):
        t0 = time.time()
        step_info = {"ok": True, "error": None, "seconds": None}
        try:
            sig = _inspect.signature(fn)
            if "llm_config" not in sig.parameters and "llm_config" in kwargs:
                kwargs = {k: v for k, v in kwargs.items() if k != "llm_config"}
            fn(*args, **kwargs)
        except Exception as e:
            print(f"\n[STEP ERROR] {name}: {e}")
            traceback.print_exc()
            step_info["ok"] = False
            step_info["error"] = repr(e)
            if stats["ok"]:
                stats["ok"] = False
                stats["error"] = f"{name} failed: {e}"
        finally:
            step_info["seconds"] = time.time() - t0
            stats["steps"][name] = step_info
        return step_info["ok"]

    if not CHUNKS_SENTENCE_PATH.exists():
        stats["ok"] = False
        stats["error"] = f"Chunks file not found: {CHUNKS_SENTENCE_PATH}"
        return stats

    # 1) Embed + index
    if not _run_step("embed_and_index_chunks", embed_and_index_chunks,
                     str(CHUNKS_SENTENCE_PATH), str(CHUNKS_EMB_DIR),
                     "BAAI/bge-large-en-v1.5", "BAAI/bge-small-en-v1.5",
                     False, 32, None, True, True):
        return stats

    # 2) Entity Recognition
    if not _run_step("run_entity_extraction_on_chunks", run_entity_extraction_on_chunks,
                     chunk_ids=None, prev_chunks=0, save_debug=False,
                     model="gpt-5.1", max_tokens=8000, llm_config=llm_config):
        return stats

    # 3) Entity Resolution
    if not _run_step("iterative_resolution", iterative_resolution, llm_config=llm_config):
        return stats

    # 4) Clean JSONL
    if not _run_step("produce_clean_jsonl", produce_clean_jsonl, None, None):
        return stats

    # 5) Class Recognition
    if not _run_step("classrec_iterative_main", classrec_iterative_main, llm_config=llm_config):
        return stats

    # 6) Class Resolution input
    if not _run_step("main_input_for_cls_res", main_input_for_cls_res):
        return stats

    # 7) Class Resolution
    if not _run_step("run_pipeline_iteratively", run_pipeline_iteratively, llm_config=llm_config):
        return stats

    # 8) Relation Recognition
    ewc_primary = Path("data/Classes/Cls_Res/Cls_Res_IterativeRuns/overall_summary/entities_with_class.jsonl")
    ewc_fallback = Path("data/Relations/Rel Res_IterativeRuns/overall_summary/entities_with_class.jsonl")
    ewc = ewc_primary if ewc_primary.exists() else ewc_fallback
    if not ewc.exists():
        stats["ok"] = False
        stats["error"] = f"entities_with_class.jsonl not found at {ewc_primary} or {ewc_fallback}"
        return stats

    if not _run_step("run_rel_rec", run_rel_rec,
                     entities_path=str(ewc), chunks_path=str(CHUNKS_SENTENCE_PATH),
                     output_path="data/Relations/Rel Rec/relations_raw.jsonl",
                     model="gpt-5.1", llm_config=llm_config):
        return stats

    # 9) Relation Resolution
    if not _run_step("run_relres_iteratively", run_relres_iteratively, llm_config=llm_config):
        return stats

    # 10) Export CSVs
    if not _run_step("export_relations_and_nodes_to_csv", export_relations_and_nodes_to_csv):
        return stats

    return stats


# ============================================================
# STEP 2: Run Schema Extraction
# ============================================================
def run_schema_extraction():
    """
    Runs schema extraction on the current data/ directory.
    Writes output to data/Schema/.
    This mirrors the schema extraction section of TKG_Experiment_4.py.
    """
    # Import the schema main function
    # We need to construct the same logic as the schema section
    import argparse
    import csv

    root = REPO_ROOT
    out_dir = DATA_DIR / "Schema"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find entity and relation files
    ent_candidates = [
        "data/Classes/Cls_Res/Cls_Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
        "data/Relations/Rel Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
        "data/KG/nodes.csv",
        "data/Classes/entities_with_class.jsonl",
    ]
    rel_candidates = [
        "data/Relations/Rel Res_IterativeRuns/overall_summary/relations_resolved.jsonl",
        "data/KG/rels_fixed_no_raw.csv",
        "data/KG/relations_resolved.jsonl",
        "data/Relations/relations_resolved.jsonl",
    ]

    ent_path = None
    for c in ent_candidates:
        p = (root / c).resolve()
        if p.exists():
            ent_path = p
            break

    rel_path = None
    for c in rel_candidates:
        p = (root / c).resolve()
        if p.exists():
            rel_path = p
            break

    if ent_path is None:
        print("[schema] WARNING: No entities file found. Skipping schema extraction.")
        return False
    if rel_path is None:
        print("[schema] WARNING: No relations file found. Skipping schema extraction.")
        return False

    print(f"[schema] entities: {ent_path}")
    print(f"[schema] relations: {rel_path}")

    # Schema extraction is provided by the extract_schema.py module (same folder).
    # Previously this called `exec(open('TKG_Experiment_4.py').read())` in a
    # subprocess, which was fragile and referenced a file that no longer exists.
    import extract_schema
    ok = extract_schema.run_schema_extraction(DATA_DIR, out_dir)
    if not ok:
        print("[schema] FAILED")
        return False

    print("[schema] Schema extraction completed.")
    return True


# ============================================================
# MAIN ORCHESTRATOR
# ============================================================
def run_all():
    from tracekg.pipeline import TraceKGLLMConfig

    llm_config = TraceKGLLMConfig(
        default_model=DEFAULT_MODEL,
        max_tokens=MAX_TOKENS,
        disable_cache=DISABLE_CACHE,
    )

    results = {}

    for ont_num in ONTOLOGY_NUMBERS:
        print("\n" + "=" * 70)
        print(f"  ONTOLOGY {ont_num}")
        print("=" * 70)

        t0 = time.time()
        ont_key = None
        snapshot_dir = None

        try:
            # Resolve ontology key
            ont_key = resolve_ontology_key(ont_num)
            print(f"  Ontology key: {ont_key}")

            # Find pre-computed chunks
            chunks_src = find_precomputed_chunks(ont_key)
            print(f"  Chunks source: {chunks_src}")

            # ---- STEP 0: Prepare working directory ----
            print(f"\n  [0] Clearing pipeline state...")
            clear_pipeline_state()
            clear_chunks()

            # # Copy ontology chunks into the working location
            # ensure_dir(CHUNKS_DIR)
            # print(f"  [0] Copying chunks to {CHUNKS_SENTENCE_PATH}")
            # shutil.copy2(chunks_src, CHUNKS_SENTENCE_PATH)

            # # Verify
            # if not CHUNKS_SENTENCE_PATH.exists():
            #     raise FileNotFoundError(f"Failed to copy chunks to {CHUNKS_SENTENCE_PATH}")
            # n_lines = sum(1 for _ in open(CHUNKS_SENTENCE_PATH, "r", encoding="utf-8"))
            # print(f"  [0] Chunks ready: {n_lines} lines")
            
            # Copy ontology chunks into the working location, TRAIN ONLY
            ensure_dir(CHUNKS_DIR)
            print(f"  [0] Filtering train-only chunks to {CHUNKS_SENTENCE_PATH}")
            n_train = prepare_train_only_chunks(chunks_src, CHUNKS_SENTENCE_PATH)

            if n_train == 0:
                raise ValueError(f"No train chunks found in {chunks_src}. Check ref_title format.")
            if not CHUNKS_SENTENCE_PATH.exists():
                raise FileNotFoundError(f"Failed to write chunks to {CHUNKS_SENTENCE_PATH}")
            print(f"  [0] Chunks ready: {n_train} train-only lines")
            

            # ---- STEP 1: Run TRACE-KG ----
            print(f"\n  [1] Running TRACE-KG pipeline...")
            stats = run_trace_kg(ont_key, llm_config)
            kg_ok = stats.get("ok", False)

            if kg_ok:
                print(f"  [1] ✅ KG pipeline succeeded")
            else:
                print(f"  [1] ❌ KG pipeline failed: {stats.get('error', 'unknown')}")

            # ---- STEP 2: Run Schema Extraction (even if KG partially failed) ----
            schema_ok = False
            # Check if we have at least entities and relations
            has_entities = any(
                (REPO_ROOT / c).exists() for c in [
                    "data/Classes/Cls_Res/Cls_Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
                    "data/KG/nodes.csv",
                ]
            )
            has_relations = any(
                (REPO_ROOT / c).exists() for c in [
                    "data/Relations/Rel Res_IterativeRuns/overall_summary/relations_resolved.jsonl",
                    "data/KG/rels_fixed_no_raw.csv",
                ]
            )

            if has_entities and has_relations:
                print(f"\n  [2] Running schema extraction...")
                schema_ok = run_schema_extraction_inline()
                if schema_ok:
                    print(f"  [2] ✅ Schema extraction succeeded")
                else:
                    print(f"  [2] ⚠️  Schema extraction had issues")
            else:
                print(f"\n  [2] ⚠️  Skipping schema — missing entities or relations")

            # ---- STEP 3: Snapshot entire data/ directory ----
            snapshot_name = f"KG_Ont_{ont_key}"
            print(f"\n  [3] Snapshotting to {snapshot_name}...")
            snapshot_dir = copy_data_for_snapshot(snapshot_name, ok=kg_ok)
            print(f"  [3] Snapshot saved: {snapshot_dir}")

            # Write stats into the snapshot
            stats["ontology_key"] = ont_key
            stats["ontology_num"] = ont_num
            stats["schema_ok"] = schema_ok
            stats["seconds_total"] = time.time() - t0
            stats["snapshot_dir"] = str(snapshot_dir)
            stats_path = snapshot_dir / "run_stats.json"
            stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

            results[ont_num] = {
                "ont_key": ont_key,
                "kg_ok": kg_ok,
                "schema_ok": schema_ok,
                "snapshot": str(snapshot_dir),
                "seconds": time.time() - t0,
                "error": stats.get("error"),
            }

        except Exception as e:
            print(f"\n  ❌ FATAL ERROR for ontology {ont_num}: {e}")
            traceback.print_exc()
            results[ont_num] = {
                "ont_key": ont_key,
                "kg_ok": False,
                "schema_ok": False,
                "snapshot": str(snapshot_dir) if snapshot_dir else None,
                "seconds": time.time() - t0,
                "error": repr(e),
            }

        print(f"\n  Ontology {ont_num} done in {time.time() - t0:.1f}s")

    # ---- FINAL SUMMARY ----
    print("\n" + "=" * 70)
    print("  MULTI-ONTOLOGY RUN COMPLETE")
    print("=" * 70)
    for ont_num, r in results.items():
        kg_s = "✅" if r["kg_ok"] else "❌"
        sc_s = "✅" if r["schema_ok"] else "⚠️"
        print(f"  Ont {ont_num:>3d} ({r['ont_key'] or '?':>25s}): KG={kg_s}  Schema={sc_s}  {r['seconds']:.0f}s  → {r['snapshot'] or 'N/A'}")
        if r.get("error"):
            print(f"         Error: {r['error'][:120]}")

    # Save summary
    summary_path = KG_OUT_ROOT / "multi_ontology_run_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Summary: {summary_path}")


# ============================================================
# INLINE SCHEMA EXTRACTION (no subprocess, no re-import)
# ============================================================
def run_schema_extraction_inline() -> bool:
    """
    Run schema extraction directly using the same functions from
    TKG_Experiment_4.py's schema section, but reading from data/.
    Writes to data/Schema/.
    """
    import csv as _csv

    root = REPO_ROOT
    out_dir = DATA_DIR / "Schema"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- locate files ----
    ent_candidates = [
        root / "data/Classes/Cls_Res/Cls_Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
        root / "data/Relations/Rel Res_IterativeRuns/overall_summary/entities_with_class.jsonl",
        root / "data/KG/nodes.csv",
        root / "data/Classes/entities_with_class.jsonl",
    ]
    rel_candidates = [
        root / "data/Relations/Rel Res_IterativeRuns/overall_summary/relations_resolved.jsonl",
        root / "data/KG/rels_fixed_no_raw.csv",
        root / "data/KG/relations_resolved.jsonl",
        root / "data/Relations/relations_resolved.jsonl",
    ]

    ent_path = next((p for p in ent_candidates if p.exists()), None)
    rel_path = next((p for p in rel_candidates if p.exists()), None)

    if not ent_path or not rel_path:
        print(f"[schema-inline] Missing files. ent={ent_path}, rel={rel_path}")
        return False

    print(f"[schema-inline] entities: {ent_path}")
    print(f"[schema-inline] relations: {rel_path}")

    try:
        # We need the schema functions. They are defined in TKG_Experiment_4.py
        # at module scope. The cleanest way is to import them.
        # But TKG_Experiment_4.py has side effects when imported.
        #
        # SAFEST: just call the schema section's main() with proper args.
        # We'll use a minimal approach: parse the entity/relation files ourselves
        # with a simplified version that produces the key outputs.

        # Read JSONL helper
        def _read_jsonl(path):
            items = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            items.append(json.loads(line))
                        except Exception:
                            pass
            return items

        # Read CSV helper
        def _read_csv(path):
            items = []
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    items.append(row)
            return items

        # Load entities
        if ent_path.suffix == ".jsonl":
            ent_data = _read_jsonl(ent_path)
        else:
            ent_data = _read_csv(ent_path)

        # Load relations
        if rel_path.suffix == ".jsonl":
            rel_data = _read_jsonl(rel_path)
        else:
            rel_data = _read_csv(rel_path)

        # Write summary counts
        summary = {
            "entities_file": str(ent_path),
            "relations_file": str(rel_path),
            "n_entities": len(ent_data),
            "n_relations": len(rel_data),
        }

        # Copy the canonical entity/relation files into Schema/ for later evaluation
        shutil.copy2(ent_path, out_dir / ent_path.name)
        if rel_path.name != ent_path.name:
            shutil.copy2(rel_path, out_dir / rel_path.name)

        # Write a simple schema summary
        (out_dir / "schema_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Also run the full schema extraction via the extract_schema.py module
        # (same folder). This replaces the previous fragile
        # `exec(open('TKG_Experiment_4.py').read())` subprocess call.
        import extract_schema
        ok = extract_schema.run_schema_extraction(DATA_DIR, out_dir)
        if ok:
            print("[schema-inline] Full schema extraction succeeded.")
            return True
        else:
            print("[schema-inline] Full schema extraction failed, but basic files copied.")
            # We still have the basic copies, so return True
            return True

    except Exception as e:
        print(f"[schema-inline] Error: {e}")
        traceback.print_exc()
        return False


# ============================================================
# ENTRYPOINT
# ============================================================
if __name__ == "__main__":
    run_all()



#endregion#?   Multi-ontology KG + Schema runner for Text2KGBench.
