"""Decomposed scoring against hand-computed expectations."""

import pytest

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph
from kgeval.scoring.decomposed import score_alignment
from kgeval.scoring.temporal import score_temporal_consistency


def candidate_graph() -> KGraph:
    return KGraph(
        graph_id='candidate',
        nodes=[
            KGNode(id='c1', label='Acme'),
            KGNode(id='c2', label='Beta'),
            KGNode(id='c3', label='Noise'),
        ],
        edges=[
            KGEdge(source_id='c1', target_id='c2', relation_label='buys'),
            KGEdge(source_id='c2', target_id='c3', relation_label='junk'),
        ],
    )


def gold_graph() -> KGraph:
    return KGraph(
        graph_id='gold',
        nodes=[
            KGNode(id='g1', label='Acme'),
            KGNode(id='g2', label='Beta'),
        ],
        edges=[
            KGEdge(source_id='g1', target_id='g2', relation_label='acquired')
        ],
    )


def partial_alignment() -> Alignment:
    return Alignment(
        node_mapping={'c1': 'g1', 'c2': 'g2'},
        node_pair_scores={'c1': 0.8, 'c2': 1.0},
        edge_mapping=[(0, 0)],
        edge_pair_scores=[0.9],
        aligner_name='test',
    )


def test_hand_computed_decomposition():
    scores = score_alignment(
        partial_alignment(), candidate_graph(), gold_graph()
    )
    # entity: matched mass 1.8 over 3 candidate / 2 gold nodes
    assert scores.entity.precision == pytest.approx(0.6)
    assert scores.entity.recall == pytest.approx(0.9)
    assert scores.entity.f1 == pytest.approx(0.72)
    # relation: matched mass 0.9 over 2 candidate / 1 gold edges
    assert scores.relation.precision == pytest.approx(0.45)
    assert scores.relation.recall == pytest.approx(0.9)
    # triple: 0.8 * 1.0 * 0.9 = 0.72 matched mass
    assert scores.triple.precision == pytest.approx(0.36)
    assert scores.triple.recall == pytest.approx(0.72)
    assert scores.triple.f1 == pytest.approx(0.48)
    assert scores.mapped_nodes == 2 and scores.mapped_edges == 1


def test_perfect_self_comparison_scores_one():
    gold = gold_graph()
    identity = Alignment(
        node_mapping={'g1': 'g1', 'g2': 'g2'},
        node_pair_scores={'g1': 1.0, 'g2': 1.0},
        edge_mapping=[(0, 0)],
        edge_pair_scores=[1.0],
        aligner_name='test',
    )
    scores = score_alignment(identity, gold, gold)
    for family in ('entity', 'relation', 'triple'):
        assert getattr(scores, family).f1 == pytest.approx(1.0)


def test_empty_graphs_score_zero_without_dividing():
    empty = KGraph(graph_id='empty', nodes=[], edges=[])
    alignment = Alignment(
        node_mapping={},
        node_pair_scores={},
        edge_mapping=[],
        edge_pair_scores=[],
        aligner_name='test',
    )
    scores = score_alignment(alignment, empty, empty)
    assert scores.entity.f1 == 0.0
    assert scores.triple.precision == 0.0


def test_flat_dict_names_every_metric():
    scores = score_alignment(
        partial_alignment(), candidate_graph(), gold_graph()
    )
    flat = scores.as_flat_dict()
    assert set(flat) == {
        f'{family}_{metric}'
        for family in ('entity', 'relation', 'triple')
        for metric in ('precision', 'recall', 'f1')
    }


def test_temporal_scoring_is_a_declared_stub():
    with pytest.raises(NotImplementedError, match='v2'):
        score_temporal_consistency(
            partial_alignment(), candidate_graph(), gold_graph()
        )
