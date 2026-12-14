# Contributing to TRACE-KG

Thanks for your interest! Contributions, bug reports, and questions are all welcome.

## Reporting bugs / asking questions

Open an [issue](https://github.com/mosadddeq01/TRACE-KG/issues). For a bug, please include:

- what you ran (the exact command),
- what happened vs. what you expected,
- your OS, Python version, and whether you installed via `pip` or `conda`.

## Development setup

```bash
git clone https://github.com/mosadddeq01/TRACE-KG.git
cd TRACE-KG
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

## Before opening a pull request

- Keep changes focused; describe the motivation in the PR.
- Run a quick sanity check:

  ```bash
  python -m py_compile tracekg/*.py
  python -c "import tracekg"
  ruff check tracekg
  ```

- If you change pipeline behaviour, note it clearly — the core engine in
  [`tracekg/pipeline.py`](tracekg/pipeline.py) is preserved research code and reviewers will
  want to understand any functional change.
- If you touch the experiments, say which script and dataset you tested against.

## Code of conduct

Be respectful and constructive. We follow the spirit of the
[Contributor Covenant](https://www.contributor-covenant.org/).
