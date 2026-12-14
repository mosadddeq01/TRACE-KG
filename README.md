<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/logo-dark.png">
  <img src="docs/figures/logo.png" alt="TRACE-KG" width="440">
</picture>

# TRACE-KG

**Traceable Context-Enriched Knowledge Graph Generation with Induced Schemas**

[![Paper](https://img.shields.io/badge/arXiv-2604.03496-b31b1b.svg)](https://arxiv.org/abs/2604.03496)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

*Turn long, technical documents into a knowledge graph **and** its schema at the same time —
with every fact traceable back to the sentence it came from.*

</div>

---

## What is TRACE-KG?

TRACE-KG is an LLM pipeline that builds a **context-enriched knowledge graph** from raw text
while **inducing a schema** (entity classes + relation types) directly from the data — no
predefined ontology required. It targets the hard case that breaks most KG builders: lengthy,
dense technical documents full of context-dependent facts.

Three ideas set it apart:

- **Induced schema, not hand-built ontology.** Entity classes and relation types are
  discovered and resolved from the text itself, giving a coherent, reusable semantic scaffold.
- **Qualified / conditional relations.** Relations carry structured *qualifiers*, so facts that
  only hold under certain conditions are captured faithfully instead of being flattened.
- **Full traceability.** Every entity, class, and relation is linked back to the source chunk,
  so the graph is auditable all the way down to the evidence.

> 📄 Read the paper: **[Traceable Context-Enriched Knowledge Graph Generation with Induced Schemas](https://arxiv.org/abs/2604.03496)**
> (Abolhasani, Ba, He, Pan).

## How it works

<div align="center">
  <img src="docs/figures/pipeline_overview.png" alt="TRACE-KG pipeline overview" width="100%">
  <br>
  <em>Figure 1 — The TRACE-KG pipeline: multimodal document processing &amp; chunking (1–2),
  entity recognition &amp; resolution (3–4), entity-class recognition &amp; resolution — the
  induced schema (5–6), relation recognition &amp; resolution (7–8), the assembled knowledge
  graph (9), and the induced entity/relation schema (10).</em>
</div>

Simplified flow:

```mermaid
flowchart LR
    A[Document text] --> B[1. Chunking<br/>token-driven sentences]
    B --> C[2. Embed + FAISS index]
    C --> D[3. Entity recognition<br/>LLM, context-aware]
    D --> E[4. Entity resolution<br/>embed · cluster · LLM]
    E --> F[5-8. Schema induction<br/>class recognition + resolution]
    F --> G[9. Relation recognition<br/>LLM, qualified relations]
    G --> H[10. Relation resolution<br/>canonicalize + merge]
    H --> I[11. KG export<br/>nodes.csv + relations.csv]
```

Each stage writes a traceable artifact to disk, so you can inspect the graph as it is built.
See [`docs/architecture.md`](docs/architecture.md) for a stage-by-stage walkthrough.

## Installation

Requires **Python 3.11+** and an **OpenAI API key**.

```bash
git clone https://github.com/mosadddeq01/TRACE-KG.git
cd TRACE-KG

# pip
pip install -e .
python -m spacy download en_core_web_sm

# …or conda
conda env create -f environment.yml
conda activate tracekg
python -m spacy download en_core_web_sm
```

> ⚙️ Install the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your
> platform (CPU or CUDA). The first run also downloads the `BAAI/bge-large-en-v1.5` embedding
> model (~1.3 GB).

## Quickstart

A small sample document (a SEMI-E10 equipment-maintenance standard) ships in
[`data/sample/`](data/sample/). Build a knowledge graph from it:

```bash
export OPENAI_API_KEY=sk-...

# Run the bundled sample (essay id 200) end-to-end:
trace-kg run

# …equivalently:
python -m tracekg run --input data/sample/In_Plain_Text.json --ids 200
```

The result lands in `KGs_from_Essays/KG_Essay_200/`:

| File | Contents |
|------|----------|
| `data/KG/nodes.csv` | Resolved entities with their induced classes |
| `data/KG/rels_fixed_no_raw.csv` | Resolved relations (subject, relation, object, qualifiers) |
| `data/Classes/`, `data/Relations/`, `data/Entities/` | Per-stage traceable artifacts |

Run on your own corpus by pointing `--input` at a JSON list of
`{"id": <int>, "title": "...", "text": "..."}` records and listing the ids to process:

```bash
trace-kg run --input my_corpus.json --ids 1 2 3 --model gpt-5.1
```

> 💡 A real run makes one LLM call per chunk/cluster across all stages, so it consumes API
> credits and takes a while on long documents. Start with one short document.

## Pipeline stages

| # | Stage | Function (`tracekg.pipeline`) | Output |
|---|-------|------------------------------|--------|
| 1 | Chunking | `sentence_chunks_token_driven` | `chunks_sentence.jsonl` |
| 2 | Embedding + index | `embed_and_index_chunks` | FAISS index |
| 3 | Entity recognition | `run_entity_extraction_on_chunks` | `entities_raw.jsonl` |
| 4 | Entity resolution | `iterative_resolution` | resolved entities |
| 5 | Class-input build | `produce_clean_jsonl` | class-rec input |
| 6 | Class recognition | `classrec_iterative_main` | candidate classes |
| 7 | Class-res input | `main_input_for_cls_res` | class-res input |
| 8 | Class resolution | `run_pipeline_iteratively` | `entities_with_class.jsonl` |
| 9 | Relation recognition | `run_rel_rec` | `relations_raw.jsonl` |
| 10 | Relation resolution | `run_relres_iteratively` | resolved relations |
| 11 | KG export | `export_relations_and_nodes_to_csv` | `nodes.csv`, relations CSV |

Prompts for every LLM stage live in [`tracekg/prompts.py`](tracekg/prompts.py).

## Repository layout

```
tracekg/            Installable package (the pipeline engine + CLI)
  pipeline.py       Core engine: all 11 stages
  prompts.py        LLM prompt templates for each stage
  generator.py      Orchestrator over a set of documents
  multimodal.py     Optional: vision-model PDF reader for figures/tables
  cli.py            `trace-kg` command-line interface
data/sample/        Bundled example document
examples/           Runnable end-to-end demo
experiments/        Scripts to reproduce the paper's evaluations
  mine1/            MINE-1 benchmark (vs KG-Gen, GraphRAG, OpenIE, AutoSchemaKG)
  text2kgbench/     Text2KGBench schema evaluation
docs/               Architecture notes and diagrams
```

## Reproducing the paper's experiments

The `experiments/` folder contains the evaluation harnesses used in the paper, split into
individually-runnable scripts. They need extra dependencies:

```bash
pip install -e ".[experiments]"
```

See [`experiments/README.md`](experiments/README.md) for what each script reproduces and the
baselines/datasets involved (MINE-1, Text2KGBench, KG-Gen, GraphRAG, OpenIE, AutoSchemaKG).

## Citation

If TRACE-KG is useful in your research, please cite:

```bibtex
@article{abolhasani2026tracekg,
  title   = {Traceable Context-Enriched Knowledge Graph Generation with Induced Schemas},
  author  = {Abolhasani, Mohammad Sadeq and Ba, Yang and He, Yixuan and Pan, Rong},
  journal = {arXiv preprint arXiv:2604.03496},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.03496}
}
```

## License

Released under the [MIT License](LICENSE).
