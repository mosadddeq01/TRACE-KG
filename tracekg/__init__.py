"""TRACE-KG: Traceable Context-Enriched Knowledge Graph generation with induced schemas.

Reference implementation for the paper
"Traceable Context-Enriched Knowledge Graph Generation with Induced Schemas"
(Abolhasani, Ba, He, Pan).

The heavy pipeline modules (``tracekg.pipeline``, ``tracekg.generator``) pull in large
scientific dependencies (torch, transformers, faiss, dspy, ...), so they are intentionally
*not* imported here. Import them explicitly when needed, or use the ``trace-kg`` CLI:

    from tracekg.generator import generate_trace_kgs
    generate_trace_kgs(essay_ids=[200], default_model="gpt-5.1")
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
