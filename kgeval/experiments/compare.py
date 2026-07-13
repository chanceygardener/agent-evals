"""One intrinsic comparison: candidate graph vs gold graph.

Pipeline: load both graphs -> canonical re-embedding -> align ->
(optionally adjudicate borderline matches) -> score -> log decomposed
scores to Langfuse under the intrinsic/ namespace, attached to a
kg-comparison trace.
"""

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel

from kgeval.adapters.gold_yaml import load_gold_graph
from kgeval.align.base import Alignment, get_aligner
from kgeval.config import KgevalConfig, load_kgeval_config
from kgeval.graphmodel.embedding import CanonicalEncoder
from kgeval.graphmodel.schema import KGraph
from kgeval.scoring.adjudication import (
    AdjudicateFn,
    adjudicate_borderline_edges,
)
from kgeval.scoring.decomposed import (
    GraphComparisonScores,
    score_alignment,
)
from kgeval.tracing import (
    intrinsic_score_name,
    record_metric_score,
    traced_span,
)

logger = logging.getLogger(__name__)

CandidateLoader = Callable[[str], Awaitable[KGraph]]


class ComparisonReport(BaseModel):
    """Everything one compare run produced."""

    candidate_graph_id: str
    gold_graph_id: str
    aligner_name: str
    scores: GraphComparisonScores
    alignment: Alignment
    experiment_run_id: str | None = None


async def _default_candidate_loader(group_id: str) -> KGraph:
    # Local import: the neo4j extra is only required when actually
    # loading from a live graph store.
    from kgeval.adapters.graphiti_neo4j import (
        build_neo4j_driver,
        load_group_graph,
    )

    driver = build_neo4j_driver()
    try:
        return await load_group_graph(driver, group_id)
    finally:
        await driver.close()


async def run_comparison(
    candidate_group_id: str,
    gold_path: Path,
    aligner_name: str,
    config: KgevalConfig | None = None,
    load_candidate: CandidateLoader | None = None,
    encoder: CanonicalEncoder | None = None,
    adjudicate_fn: AdjudicateFn | None = None,
    experiment_run_id: str | None = None,
) -> ComparisonReport:
    """Score one extracted graph against one gold graph."""
    resolved_config = config or load_kgeval_config()
    loader = load_candidate or _default_candidate_loader
    candidate = await loader(candidate_group_id)
    gold = load_gold_graph(gold_path)

    resolved_encoder = encoder or CanonicalEncoder(
        model_name=resolved_config.encoder_model
    )
    candidate = resolved_encoder.embed_graph(candidate)
    gold = resolved_encoder.embed_graph(gold)

    alignment = get_aligner(aligner_name, resolved_config).align(
        candidate, gold
    )
    if adjudicate_fn is not None:
        alignment = await adjudicate_borderline_edges(
            alignment,
            candidate,
            gold,
            resolved_config.tau_rel,
            resolved_config.tau_band,
            adjudicate_fn,
        )
    scores = score_alignment(alignment, candidate, gold)
    _record_intrinsic_scores(
        scores,
        candidate_group_id=candidate_group_id,
        gold_graph_id=gold.graph_id,
        aligner_name=aligner_name,
        experiment_run_id=experiment_run_id,
    )
    return ComparisonReport(
        candidate_graph_id=candidate.graph_id,
        gold_graph_id=gold.graph_id,
        aligner_name=aligner_name,
        scores=scores,
        alignment=alignment,
        experiment_run_id=experiment_run_id,
    )


def _record_intrinsic_scores(
    scores: GraphComparisonScores,
    candidate_group_id: str,
    gold_graph_id: str,
    aligner_name: str,
    experiment_run_id: str | None,
) -> None:
    """Attach every decomposed metric to one kg-comparison trace."""
    with traced_span(
        'kg-comparison',
        candidate_group_id=candidate_group_id,
        gold_graph_id=gold_graph_id,
        aligner=aligner_name,
    ) as span:
        trace_id = getattr(span, 'trace_id', None)
        metadata = {
            'candidate_group_id': candidate_group_id,
            'gold_graph_id': gold_graph_id,
            'aligner': aligner_name,
            'counts': scores.model_dump(
                include={
                    'mapped_nodes',
                    'candidate_nodes',
                    'gold_nodes',
                    'mapped_edges',
                    'candidate_edges',
                    'gold_edges',
                }
            ),
        }
        for metric_name, value in scores.as_flat_dict().items():
            record_metric_score(
                intrinsic_score_name(metric_name),
                value,
                trace_id=trace_id,
                metadata=metadata,
                experiment_run_id=experiment_run_id,
            )
