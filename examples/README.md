# Examples

## `run_demo.py` — end-to-end on the sample document

Builds a knowledge graph from the bundled SEMI-E10 sample (`data/sample/In_Plain_Text.json`).

```bash
pip install -e .
python -m spacy download en_core_web_sm
export OPENAI_API_KEY=sk-...

python examples/run_demo.py
```

Output appears in `KGs_from_Essays/KG_Essay_200/`:

- `data/KG/nodes.csv` — resolved entities + induced classes
- `data/KG/rels_fixed_no_raw.csv` — resolved relations with qualifiers

This is the same thing `trace-kg run` does; the script is here to read and adapt. To run on
your own corpus, pass a JSON list of `{"id", "title", "text"}` records:

```bash
trace-kg run --input your_corpus.json --ids 1 2 3
```

> A real run makes one LLM call per chunk/cluster across all stages, so it uses API credits
> and takes a few minutes on a short document. Start small.
