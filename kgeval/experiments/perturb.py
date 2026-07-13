"""Self-consistency of extraction, no gold graph required.

Ingest the same document N times into fresh graph namespaces, then
score every pair of resulting graphs against each other. Stable
extraction pipelines produce mutually similar graphs; high variance
means fidelity-vs-gold numbers ride extraction noise. Because
alignment scoring is asymmetric, each unordered pair is scored in
both directions and averaged.
"""

import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from itertools import combinations

import numpy as np
from pydantic import BaseModel

from kgeval.align.base import get_aligner
from kgeval.config import KgevalConfig, load_kgeval_config
from kgeval.graphmodel.embedding import CanonicalEncoder
from kgeval.graphmodel.schema import KGraph
from kgeval.scoring.decomposed import score_alignment
from kgeval.targets.protocol import SupportsIngest
from kgeval.tracing import (
    intrinsic_score_name,
    record_metric_score,
    traced_span,
)

logger = logging.getLogger(__name__)

GraphLoader = Callable[[str], Awaitable[KGraph]]


class SelfConsistencyMetric(BaseModel):
    """Distribution of one metric over all graph pairs."""

    mean: float
    std: float
    minimum: float


class SelfConsistencyReport(BaseModel):
    """Outcome of one perturbation run."""

    document_title: str
    runs: int
    group_ids: list[str]
    metrics: dict[str, SelfConsistencyMetric]
    experiment_run_id: str


def _slugify(title: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', title.casefold()).strip('-')


async def _default_graph_loader(group_id: str) -> KGraph:
    from kgeval.adapters.graphiti_neo4j import (
        build_neo4j_driver,
        load_group_graph,
    )

    driver = build_neo4j_driver()
    try:
        return await load_group_graph(driver, group_id)
    finally:
        await driver.close()


async def run_self_consistency(
    target: SupportsIngest,
    document_title: str,
    content: str,
    n: int,
    aligner_name: str,
    config: KgevalConfig | None = None,
    load_graph: GraphLoader | None = None,
    encoder: CanonicalEncoder | None = None,
    experiment_run_id: str | None = None,
) -> SelfConsistencyReport:
    """Ingest N times, score all pairs against each other."""
    if n < 2:
        raise ValueError('self-consistency needs at least 2 runs')
    resolved_config = config or load_kgeval_config()
    loader = load_graph or _default_graph_loader
    run_id = experiment_run_id or uuid.uuid4().hex[:8]
    slug = _slugify(document_title)

    group_ids: list[str] = []
    for index in range(1, n + 1):
        group_id = f'perturb__{slug}__{run_id}__{index}'
        await target.ingest_document(
            document_title=document_title,
            content=content,
            group_id_override=group_id,
        )
        group_ids.append(group_id)
        logger.info('perturbation ingest %d/%d -> %s', index, n, group_id)

    resolved_encoder = encoder or CanonicalEncoder(
        model_name=resolved_config.encoder_model
    )
    graphs = [
        resolved_encoder.embed_graph(await loader(group_id))
        for group_id in group_ids
    ]
    aligner = get_aligner(aligner_name, resolved_config)

    per_pair: list[dict[str, float]] = []
    for left, right in combinations(range(n), 2):
        forward = score_alignment(
            aligner.align(graphs[left], graphs[right]),
            graphs[left],
            graphs[right],
        ).as_flat_dict()
        backward = score_alignment(
            aligner.align(graphs[right], graphs[left]),
            graphs[right],
            graphs[left],
        ).as_flat_dict()
        per_pair.append(
            {name: (forward[name] + backward[name]) / 2.0 for name in forward}
        )

    metrics = {
        name: SelfConsistencyMetric(
            mean=float(np.mean(values)),
            std=float(np.std(values)),
            minimum=float(np.min(values)),
        )
        for name in per_pair[0]
        for values in [[pair[name] for pair in per_pair]]
    }
    _record_self_consistency_scores(
        metrics, document_title, aligner_name, group_ids, run_id
    )
    return SelfConsistencyReport(
        document_title=document_title,
        runs=n,
        group_ids=group_ids,
        metrics=metrics,
        experiment_run_id=run_id,
    )


def _record_self_consistency_scores(
    metrics: dict[str, SelfConsistencyMetric],
    document_title: str,
    aligner_name: str,
    group_ids: list[str],
    experiment_run_id: str,
) -> None:
    with traced_span(
        'kg-self-consistency',
        document_title=document_title,
        aligner=aligner_name,
        runs=len(group_ids),
    ) as span:
        trace_id = getattr(span, 'trace_id', None)
        for name, metric in metrics.items():
            record_metric_score(
                intrinsic_score_name(f'self_consistency/{name}'),
                metric.mean,
                trace_id=trace_id,
                metadata={
                    'std': metric.std,
                    'minimum': metric.minimum,
                    'group_ids': group_ids,
                    'aligner': aligner_name,
                },
                experiment_run_id=experiment_run_id,
            )
