"""Command-line interface for TRACE-KG.

Thin wrapper around :func:`tracekg.generator.generate_trace_kgs`. It takes care of the
working-directory layout the pipeline expects (it reads ``./data/In_Plain_Text.json`` and
writes snapshots under ``./KGs_from_Essays/``), so you can point ``--input`` at any essays
JSON file and ``--work-dir`` at any directory.

Examples
--------
Run the bundled SEMI-E10 sample document (essay id 200)::

    export OPENAI_API_KEY=sk-...
    trace-kg run

Run your own essays file for two ids with a different model::

    trace-kg run --input my_essays.json --ids 12 34 --model gpt-5.1

Heads up: a real run calls an LLM for every chunk/cluster (costs API credits) and downloads
the ``BAAI/bge-large-en-v1.5`` embedding model (~1.3 GB) on first use.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

#: Packaged demo document (the SEMI-E10 maintenance standard, essay id 200).
DEFAULT_SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "In_Plain_Text.json"


def _cmd_run(args: argparse.Namespace) -> int:
    # Imported lazily so `trace-kg --help` / `--version` do not trigger the heavy
    # scientific stack (torch, transformers, faiss, dspy, ...).
    from . import generator

    work = Path(args.work_dir).resolve()
    (work / "data" / "pdf_to_json").mkdir(parents=True, exist_ok=True)

    src = Path(args.input).resolve() if args.input else DEFAULT_SAMPLE
    if not src.exists():
        print(f"ERROR: input essays file not found: {src}", file=sys.stderr)
        return 1

    dst = work / "data" / "In_Plain_Text.json"
    if src != dst:
        shutil.copyfile(src, dst)
        print(f"Staged input: {src}  ->  {dst}")

    if not (args.api_key or os.environ.get("OPENAI_API_KEY")):
        print(
            "WARNING: no OpenAI API key found (set OPENAI_API_KEY or pass --api-key). "
            "The run will fail when it reaches the first LLM call.",
            file=sys.stderr,
        )

    # The pipeline resolves every path relative to the current working directory.
    os.chdir(work)
    print(f"Working directory: {work}")
    print(f"Processing essay id(s): {args.ids}  |  model: {args.model}")

    generator.generate_trace_kgs(
        essay_ids=list(args.ids),
        default_model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        api_key=args.api_key,
    )

    out = work / "KGs_from_Essays"
    print(f"\nDone. Knowledge-graph snapshots written under: {out}")
    print("Each KG_Essay_<id>/ contains data/KG/nodes.csv and the resolved relations CSV.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trace-kg",
        description="Traceable Context-Enriched Knowledge Graph generation with induced schemas.",
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")

    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run the full TRACE-KG pipeline over selected essays")
    run.add_argument(
        "-i", "--input", default=None,
        help="essays JSON file (list of {id, title, text, ...}); "
             "defaults to the packaged SEMI-E10 sample document",
    )
    run.add_argument(
        "--ids", type=int, nargs="+", default=[200],
        help="essay id(s) to process (must exist in the input file; default: 200)",
    )
    run.add_argument("--model", default="gpt-5.1", help="LLM model for all stages (default: gpt-5.1)")
    run.add_argument("--work-dir", default=".", help="directory for working data/ and KGs_from_Essays/ output (default: .)")
    run.add_argument("--max-tokens", type=int, default=16000, help="max output tokens per LLM call (default: 16000)")
    run.add_argument("--temperature", type=float, default=0.0, help="LLM temperature (default: 0.0)")
    run.add_argument("--api-key", default=None, help="OpenAI API key (otherwise read from OPENAI_API_KEY)")
    run.set_defaults(func=_cmd_run)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        from . import __version__
        print(f"trace-kg {__version__}")
        return 0

    if not getattr(args, "command", None):
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
