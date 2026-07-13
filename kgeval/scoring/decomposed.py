"""Decomposed soft-count precision/recall/F1 over an Alignment.

Three views of the same correspondence, so failure modes separate:
entity (are the right things in the graph), relation (are edges
labeled with the right predicates), and triple (is the full
subject-predicate-object structure right — each matched edge weighted
by s(u,u') * s(v,v') * s(r,r')). Soft counts: a matched pair
contributes its similarity, not 1.0.
"""

from pydantic import BaseModel

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGraph


class PrecisionRecallF1(BaseModel):
    """One soft-count P/R/F1 triple."""

    precision: float
    recall: float
    f1: float

    @classmethod
    def from_counts(
        cls, matched: float, candidate_total: int, gold_total: int
    ) -> 'PrecisionRecallF1':
        precision = matched / candidate_total if candidate_total else 0.0
        recall = matched / gold_total if gold_total else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        return cls(precision=precision, recall=recall, f1=f1)


class GraphComparisonScores(BaseModel):
    """Everything one comparison produces, plus raw counts."""

    entity: PrecisionRecallF1
    relation: PrecisionRecallF1
    triple: PrecisionRecallF1
    mapped_nodes: int
    candidate_nodes: int
    gold_nodes: int
    mapped_edges: int
    candidate_edges: int
    gold_edges: int

    def as_flat_dict(self) -> dict[str, float]:
        """Metric-name -> value pairs ready for score logging."""
        flat: dict[str, float] = {}
        for family in ('entity', 'relation', 'triple'):
            scores: PrecisionRecallF1 = getattr(self, family)
            flat[f'{family}_precision'] = scores.precision
            flat[f'{family}_recall'] = scores.recall
            flat[f'{family}_f1'] = scores.f1
        return flat


def triple_weights(alignment: Alignment, candidate: KGraph) -> list[float]:
    """s(u,u') * s(v,v') * s(r,r') per matched edge pair."""
    weights: list[float] = []
    for (candidate_index, _), relation_score in zip(
        alignment.edge_mapping, alignment.edge_pair_scores
    ):
        edge = candidate.edges[candidate_index]
        weights.append(
            alignment.node_pair_scores.get(edge.source_id, 0.0)
            * alignment.node_pair_scores.get(edge.target_id, 0.0)
            * relation_score
        )
    return weights


def score_alignment(
    alignment: Alignment, candidate: KGraph, gold: KGraph
) -> GraphComparisonScores:
    """Decomposed soft P/R/F1 for one solved correspondence."""
    entity_matched = float(sum(alignment.node_pair_scores.values()))
    relation_matched = float(sum(alignment.edge_pair_scores))
    triple_matched = float(sum(triple_weights(alignment, candidate)))
    return GraphComparisonScores(
        entity=PrecisionRecallF1.from_counts(
            entity_matched, len(candidate.nodes), len(gold.nodes)
        ),
        relation=PrecisionRecallF1.from_counts(
            relation_matched, len(candidate.edges), len(gold.edges)
        ),
        triple=PrecisionRecallF1.from_counts(
            triple_matched, len(candidate.edges), len(gold.edges)
        ),
        mapped_nodes=len(alignment.node_mapping),
        candidate_nodes=len(candidate.nodes),
        gold_nodes=len(gold.nodes),
        mapped_edges=len(alignment.edge_mapping),
        candidate_edges=len(candidate.edges),
        gold_edges=len(gold.edges),
    )
