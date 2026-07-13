"""LLM adjudication of borderline-similarity edge matches.

Matched edge pairs whose relation similarity lands in the borderline
band [tau_rel, tau_rel + tau_band) are ambiguous by construction —
similar enough to pass the threshold, not similar enough to trust.
An injectable judge settles each: equivalent pins the pair's relation
score to 1.0; not-equivalent drops the pair entirely.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGraph

logger = logging.getLogger(__name__)

# (candidate_triple, gold_triple) -> equivalent?
AdjudicateFn = Callable[[str, str], Awaitable[bool]]


def render_triple(graph: KGraph, edge_index: int) -> str:
    """Human/judge-readable 'subject —relation→ object' rendering."""
    edge = graph.edges[edge_index]
    labels = {node.id: node.label for node in graph.nodes}
    return (
        f'{labels[edge.source_id]} —{edge.relation_label}→ '
        f'{labels[edge.target_id]}'
    )


async def adjudicate_borderline_edges(
    alignment: Alignment,
    candidate: KGraph,
    gold: KGraph,
    tau_rel: float,
    tau_band: float,
    adjudicate_fn: AdjudicateFn,
) -> Alignment:
    """A new Alignment with borderline edge pairs settled."""
    kept_pairs: list[tuple[int, int]] = []
    kept_scores: list[float] = []
    adjudicated = 0
    for pair, score in zip(alignment.edge_mapping, alignment.edge_pair_scores):
        if not (tau_rel <= score < tau_rel + tau_band):
            kept_pairs.append(pair)
            kept_scores.append(score)
            continue
        adjudicated += 1
        candidate_triple = render_triple(candidate, pair[0])
        gold_triple = render_triple(gold, pair[1])
        if await adjudicate_fn(candidate_triple, gold_triple):
            kept_pairs.append(pair)
            kept_scores.append(1.0)
        else:
            logger.info(
                'adjudicator rejected borderline pair: %r vs %r',
                candidate_triple,
                gold_triple,
            )
    if adjudicated:
        logger.info('adjudicated %d borderline edge pairs', adjudicated)
    return alignment.model_copy(
        update={
            'edge_mapping': kept_pairs,
            'edge_pair_scores': kept_scores,
            'meta': {
                **alignment.meta,
                'adjudicated_pairs': adjudicated,
            },
        }
    )


def baml_adjudicator(judge_client: Any = None) -> AdjudicateFn:
    """Production adjudicator backed by BAML JudgeTripleEquivalence."""
    if judge_client is None:
        from kgeval.baml_client import b as judge_client

    async def adjudicate(candidate_triple: str, gold_triple: str) -> bool:
        verdict = await judge_client.JudgeTripleEquivalence(
            candidate_triple=candidate_triple,
            gold_triple=gold_triple,
        )
        return bool(verdict.equivalent)

    return adjudicate
