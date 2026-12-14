"""Enable ``python -m tracekg`` as an alias for the ``trace-kg`` console script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
