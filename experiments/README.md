# Experiments

Scripts to reproduce the evaluations in the paper
[*Traceable Context-Enriched Knowledge Graph Generation with Induced Schemas*](https://arxiv.org/abs/2604.03496).

These were originally two large notebook-style files; here they are split into individually
runnable scripts. They need the core package plus extra dependencies:

```bash
pip install -e ".[experiments]"
```

Each script resolves paths relative to the current working directory (override with the
`TRACE_KG_ROOT` environment variable where supported). Set `OPENAI_API_KEY` for any step that
calls an LLM. Model names default to `gpt-5.1`, matching the paper.

> These are research reproduction scripts, not a polished library. Run them in order within
> each folder; each writes artifacts that later scripts read.

---

## `mine1/` — MINE-1 benchmark

Compares TRACE-KG against baselines **KG-Gen**, **GraphRAG**, **OpenIE**, and **AutoSchemaKG**
on the MINE-1 question-answering-over-KG benchmark (induced-subgraph retrieval + LLM judge).
AutoSchemaKG generation requires the [`atlas_rag`](https://github.com/HKUST-KnowComp/AutoSchemaKG)
package.

| Script | Purpose |
|--------|---------|
| `gen_autoschemakg_kgs.py` | Generate AutoSchemaKG KGs for the MINE-1 essays (baseline) |
| `inject_autoschemakg_results.py` | Merge the generated AutoSchemaKG KGs into the dataset JSON |
| `eval_mine1_v12_weighted.py` | **Main evaluation**: retrieval + GPT judge over all 5 methods, weighted multi-field embeddings for TRACE-KG |
| `eval_mine1_ablation_simple_embed.py` | Ablation: TRACE-KG with name-only ("simple") embeddings |
| `analysis_kg_quality_v4.py` | Offline KG-quality tables (structural metrics, networkx) |
| `analysis_kg_quality_v5.py` | Offline composite metrics (EGU / RWA / SCI) |
| `figures_mine1.py` | Final figures (radar, effective-accuracy, dashboard) |
| `figures_legacy/` | Superseded earlier figure iterations, kept for provenance |

## `text2kgbench/` — Text2KGBench schema evaluation

Evaluates the **induced schema** against the [Text2KGBench](https://github.com/cenguix/Text2KGBench)
reference ontologies (dbpedia-webnlg split), using a direction-relaxed LLM-as-judge pipeline.
Run roughly in this order:

| Script | Purpose |
|--------|---------|
| `download_text2kgbench.py` | Fetch the raw Text2KGBench data |
| `build_plain_text.py` | Flatten T2KGBench sentences into `In_Plain_Text.json` |
| `make_chunks_per_ontology.py` | Produce one chunk file per ontology |
| `gen_kg_single_run.py` | Run the full TRACE-KG pipeline once on the chunks |
| `extract_schema.py` | Extract the induced schema from a KG snapshot (`--input-dir` / `--output-dir`) |
| `run_multi_ontology.py` | Loop over ontologies: build KG + extract schema + snapshot |
| `build_gold_and_anchors.py` | Build gold triples and anchor reference terms to TRACE terms |
| `eval_schema_trace_vs_ref.py` | LLM-as-judge schema evaluation (TRACE vs. reference) |
| `report_schema_eval.py` | Aggregate results into figures + LaTeX tables |

**Note on `extract_schema.py`:** the original code reused schema logic by `exec()`-ing a file
named `TKG_Experiment_4.py` that was never committed to the repository. That fragile call has
been replaced: `extract_schema.py` is now the canonical schema extractor, and
`run_multi_ontology.py` imports it as a normal module (`import extract_schema`).

---

## Datasets & baselines (external)

- **MINE-1** — the paper's QA-over-KG benchmark essays.
- **Text2KGBench** — https://github.com/cenguix/Text2KGBench (dbpedia-webnlg).
- **AutoSchemaKG** (`atlas_rag`) — https://github.com/HKUST-KnowComp/AutoSchemaKG
- **KG-Gen**, **GraphRAG**, **OpenIE** — pre-generated baseline KGs referenced by the MINE-1
  dataset JSON.
