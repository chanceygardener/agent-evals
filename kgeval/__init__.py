"""kgeval: evaluation suite for KG-backed AI systems.

Provides Langfuse tracing/scoring plumbing (``kgeval.tracing``), a
neutral knowledge-graph representation with gold-graph loaders and
correspondence-free comparison metrics, a target-system plugin
protocol so any LangGraph (or other) system can register itself for
evaluation, and a Typer CLI (``kgeval``) driving experiments.
"""

__version__ = '0.1.0'
