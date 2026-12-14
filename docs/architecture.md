# Architecture

TRACE-KG converts a document into a knowledge graph **and** an induced schema in a single
pass, keeping every element traceable to its source text. This document walks through the
pipeline stage by stage. The engine lives in [`tracekg/pipeline.py`](../tracekg/pipeline.py);
the orchestration over a set of documents lives in
[`tracekg/generator.py`](../tracekg/generator.py).

## Overview

![TRACE-KG pipeline overview](figures/pipeline_overview.png)

*Figure 1 from the paper — the full TRACE-KG pipeline. The stages below map directly onto the
numbered boxes in this diagram.*

```mermaid
flowchart TD
    A[Document text<br/>In_Plain_Text.json] --> B[1 · Chunking]
    B --> C[2 · Embedding + FAISS index]
    C --> D[3 · Entity recognition]
    D --> E[4 · Entity resolution]
    E --> F[5 · Build class-rec input]
    F --> G[6 · Class recognition]
    G --> H[7 · Build class-res input]
    H --> I[8 · Class resolution]
    I --> J[9 · Relation recognition]
    J --> K[10 · Relation resolution]
    K --> L[11 · KG export<br/>nodes.csv + relations.csv]

    subgraph schema [Schema induction]
        F
        G
        H
        I
    end
```

Every stage reads and writes JSONL/JSON artifacts under a working `data/` directory, so the
intermediate state is fully inspectable. The orchestrator snapshots the whole `data/` tree
into `KGs_from_Essays/KG_Essay_<id>/` after each document.

## Stages

1. **Chunking** (`sentence_chunks_token_driven`) — splits text into token-bounded
   sentence chunks (spaCy `en_core_web_sm` for sentence segmentation). Output:
   `data/Chunks/chunks_sentence.jsonl`.
2. **Embedding + index** (`embed_and_index_chunks`) — embeds chunks with
   `BAAI/bge-large-en-v1.5` and builds a FAISS index for retrieval.
3. **Entity recognition** (`run_entity_extraction_on_chunks`) — an LLM extracts candidate
   entity mentions from each chunk, using neighbouring chunks as disambiguation context.
   Output: `data/Entities/.../entities_raw.jsonl`.
4. **Entity resolution** (`iterative_resolution`) — embeds and clusters mentions
   (HDBSCAN, optionally UMAP), then an LLM resolves each cluster into canonical entities.
   Runs iteratively until stable.
5. **Class-rec input** (`produce_clean_jsonl`) — assembles the resolved entities (with
   their source chunks) into the input for schema induction.
6. **Class recognition** (`classrec_iterative_main`) — clusters entities and asks an LLM to
   name coherent **entity classes** (the induced schema's type layer).
7. **Class-res input** (`main_input_for_cls_res`) — merges per-round class candidates into
   the class-resolution input.
8. **Class resolution** (`run_pipeline_iteratively`) — an LLM merges/splits/renames classes
   and assigns each entity a final class. Output: `entities_with_class.jsonl`.
9. **Relation recognition** (`run_rel_rec`) — for each chunk, an LLM extracts relations
   between the (already classed) entities, including structured **qualifiers** for
   conditional facts. Output: `data/Relations/Rel Rec/relations_raw.jsonl`.
10. **Relation resolution** (`run_relres_iteratively`) — canonicalizes relation names,
    groups them into relation classes, and merges duplicates. Runs iteratively.
11. **KG export** (`export_relations_and_nodes_to_csv`) — writes the final graph:
    `data/KG/nodes.csv` (entities + classes) and `data/KG/rels_fixed_no_raw.csv`
    (relations + qualifiers).

## LLM configuration

All LLM calls go through `TraceKGLLMConfig` (in `tracekg/pipeline.py`), built on
[DSPy](https://dspy.ai/). You can set a single default model or override the model per stage
(entity rec/res, class rec/res, relation rec/res) — see `generate_trace_kgs(...)` in
`tracekg/generator.py`. The default model is `gpt-5.1`.

## Traceability

Chunk ids are threaded through every stage: entities keep the chunk(s) they were mentioned
in, classes keep their member entities, and relations keep their source chunk. This is what
lets any node or edge in the final CSVs be traced back to the exact sentence that produced it.

## Multimodal preprocessing (optional)

[`tracekg/multimodal.py`](../tracekg/multimodal.py) is a standalone utility that renders PDF
pages to images and asks a vision model to produce a text surrogate for figures, tables, and
equations that plain text extraction misses. Its output can be merged into the document text
before running the pipeline. It is **not** part of the core pipeline and is invoked separately:

```bash
python -m tracekg.multimodal --pdf your.pdf --out MultiModaloutputs/out
```

## Notes on the code

`pipeline.py` is intentionally kept as a single module: the original research code relies on
Python's "last definition wins" resolution for a few repeated helpers and constants, so
splitting it into separate modules could subtly change behaviour. The published version
removes dead/commented-out code and import-time side effects, and routes execution through
`cli.py`/`generator.py`, but leaves every executed line of the algorithms untouched.
