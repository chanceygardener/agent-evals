"""Anchor safeguard: embedding proximity cannot buy anchored matches."""

import numpy as np

from alignment_helpers import ACME, ACME_SYNONYM, BETA
from kgeval.align.similarity import (
    node_similarity_matrix,
    relation_similarity_matrix,
)
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph

GOLD_ANCHOR = 'lei:5493001KJTIIGC8Y1R12'


def gold_graph() -> KGraph:
    return KGraph(
        graph_id='gold',
        nodes=[
            KGNode(
                id='g_acme',
                label='Acme Industrial',
                embedding=ACME,
                anchor_id=GOLD_ANCHOR,
            )
        ],
        edges=[],
    )


def candidate_with(
    anchor_id: str | None, label: str = 'Acme Industries'
) -> KGraph:
    return KGraph(
        graph_id='candidate',
        nodes=[
            KGNode(
                id='c1',
                label=label,
                embedding=ACME_SYNONYM,
                anchor_id=anchor_id,
            )
        ],
        edges=[],
    )


def test_embedding_close_impostor_is_zeroed_under_strict_anchor():
    similarities = node_similarity_matrix(
        candidate_with(anchor_id=None), gold_graph(), tau_node=0.5
    )
    assert similarities[0, 0] == 0.0


def test_matching_anchor_forces_full_similarity():
    similarities = node_similarity_matrix(
        candidate_with(anchor_id=GOLD_ANCHOR),
        gold_graph(),
        tau_node=0.5,
    )
    assert similarities[0, 0] == 1.0


def test_wrong_anchor_is_zeroed_even_when_lenient():
    similarities = node_similarity_matrix(
        candidate_with(anchor_id='lei:DIFFERENT'),
        gold_graph(),
        tau_node=0.5,
        strict_anchor=False,
    )
    assert similarities[0, 0] == 0.0


def test_lenient_mode_allows_exact_label_match_without_anchor():
    similarities = node_similarity_matrix(
        candidate_with(anchor_id=None, label='acme industrial'),
        gold_graph(),
        tau_node=0.5,
        strict_anchor=False,
    )
    assert similarities[0, 0] == 1.0


def test_sub_threshold_similarities_are_zeroed():
    candidate = KGraph(
        graph_id='c',
        nodes=[KGNode(id='c1', label='Beta', embedding=BETA)],
        edges=[],
    )
    gold = KGraph(
        graph_id='g',
        nodes=[KGNode(id='g1', label='Acme', embedding=ACME)],
        edges=[],
    )
    similarities = node_similarity_matrix(candidate, gold, tau_node=0.5)
    assert similarities[0, 0] == 0.0


def test_relation_similarity_thresholds_and_shape():
    edge = KGEdge(
        source_id='a',
        target_id='b',
        relation_label='acquired',
        embedding=[1.0, 0.0, 0.0],
    )
    orthogonal = KGEdge(
        source_id='a',
        target_id='b',
        relation_label='supplies',
        embedding=[0.0, 1.0, 0.0],
    )
    similarities = relation_similarity_matrix(
        [edge], [edge, orthogonal], tau_rel=0.5
    )
    assert similarities.shape == (1, 2)
    assert np.isclose(similarities[0, 0], 1.0)
    assert similarities[0, 1] == 0.0
