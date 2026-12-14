#!/usr/bin/env python3
"""End-to-end TRACE-KG demo on the bundled sample document.

This mirrors `trace-kg run` but as a plain script you can read and tweak. It builds a
knowledge graph from the SEMI-E10 sample document shipped in ``data/sample/`` and prints
where the output landed.

Prerequisites
-------------
    pip install -e .
    python -m spacy download en_core_web_sm
    export OPENAI_API_KEY=sk-...

Run
---
    python examples/run_demo.py

A real run makes many LLM calls (costs API credits) and downloads the BAAI/bge-large-en-v1.5
embedding model (~1.3 GB) on first use.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE = REPO_ROOT / "data" / "sample" / "In_Plain_Text.json"


def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY first:  export OPENAI_API_KEY=sk-...", file=sys.stderr)
        return 1

    # Reuse the packaged CLI so the working-directory setup matches `trace-kg run`.
    from tracekg.cli import main as cli_main

    print(f"Building a knowledge graph from: {SAMPLE}")
    return cli_main(["run", "--input", str(SAMPLE), "--ids", "200"])


if __name__ == "__main__":
    raise SystemExit(main())
