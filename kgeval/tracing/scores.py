"""Record evaluation results as Langfuse scores.

Intrinsic metrics (graph fidelity against gold) and extrinsic metrics
(downstream task performance) are deliberately kept in separate score
namespaces end to end; correlating them happens only at report time.
"""

import logging
from typing import Any

from kgeval.tracing.langfuse_setup import initialize_langfuse

logger = logging.getLogger(__name__)

INTRINSIC_PREFIX = 'intrinsic/'
EXTRINSIC_PREFIX = 'extrinsic/'


def intrinsic_score_name(name: str) -> str:
    """Namespace a graph-fidelity metric name."""
    return f'{INTRINSIC_PREFIX}{name}'


def extrinsic_score_name(name: str) -> str:
    """Namespace a downstream-task metric name."""
    return f'{EXTRINSIC_PREFIX}{name}'


def record_judgment_as_scores(
    trace_id: str,
    score_name: str,
    score_value: float,
    justification: str,
) -> None:
    """Attach a judge verdict to a trace as a Langfuse score."""
    client = initialize_langfuse()
    if client is None:
        logger.warning(
            'langfuse disabled; dropping score %s=%s',
            score_name,
            score_value,
        )
        return
    client.create_score(
        trace_id=trace_id,
        name=score_name,
        value=score_value,
        comment=justification,
    )


def record_metric_score(
    name: str,
    value: float,
    trace_id: str | None = None,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
    experiment_run_id: str | None = None,
) -> None:
    """Record a metric as a Langfuse score, no-op when disabled.

    ``experiment_run_id`` is stamped into the score metadata so report
    tooling can join intrinsic and extrinsic scores from one run.
    """
    client = initialize_langfuse()
    if client is None:
        logger.warning('langfuse disabled; dropping score %s=%s', name, value)
        return
    merged_metadata = dict(metadata or {})
    if experiment_run_id is not None:
        merged_metadata['experiment_run_id'] = experiment_run_id
    client.create_score(
        trace_id=trace_id,
        name=name,
        value=value,
        comment=comment,
        metadata=merged_metadata or None,
    )
