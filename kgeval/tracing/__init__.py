"""Langfuse tracing, generation logging, judges, and score recording.

Everything degrades gracefully when Langfuse keys are unconfigured so
instrumented systems run identically with or without observability.
"""

from kgeval.tracing.baml_collector_bridge import (
    new_collector,
    record_baml_generation,
)
from kgeval.tracing.langfuse_setup import (
    flush_traces,
    initialize_langfuse,
    traced_span,
)
from kgeval.tracing.scores import (
    extrinsic_score_name,
    intrinsic_score_name,
    record_judgment_as_scores,
    record_metric_score,
)

__all__ = [
    'extrinsic_score_name',
    'flush_traces',
    'initialize_langfuse',
    'intrinsic_score_name',
    'new_collector',
    'record_baml_generation',
    'record_judgment_as_scores',
    'record_metric_score',
    'traced_span',
]
