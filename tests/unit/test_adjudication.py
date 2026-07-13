"""Borderline-band adjudication with fake judges."""

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph
from kgeval.scoring.adjudication import (
    adjudicate_borderline_edges,
    render_triple,
)

TAU_REL = 0.5
TAU_BAND = 0.15


def graphs() -> tuple[KGraph, KGraph]:
    candidate = KGraph(
        graph_id='candidate',
        nodes=[
            KGNode(id='c1', label='Acme'),
            KGNode(id='c2', label='Beta'),
        ],
        edges=[
            KGEdge(source_id='c1', target_id='c2', relation_label='took over'),
            KGEdge(source_id='c2', target_id='c1', relation_label='supplies'),
        ],
    )
    gold = KGraph(
        graph_id='gold',
        nodes=[
            KGNode(id='g1', label='Acme'),
            KGNode(id='g2', label='Beta'),
        ],
        edges=[
            KGEdge(source_id='g1', target_id='g2', relation_label='acquired'),
            KGEdge(source_id='g2', target_id='g1', relation_label='ships to'),
        ],
    )
    return candidate, gold


def alignment_with_scores(scores: list[float]) -> Alignment:
    return Alignment(
        node_mapping={'c1': 'g1', 'c2': 'g2'},
        node_pair_scores={'c1': 1.0, 'c2': 1.0},
        edge_mapping=[(0, 0), (1, 1)],
        edge_pair_scores=scores,
        aligner_name='test',
    )


async def test_only_borderline_pairs_reach_the_judge():
    candidate, gold = graphs()
    seen: list[tuple[str, str]] = []

    async def judge(candidate_triple: str, gold_triple: str) -> bool:
        seen.append((candidate_triple, gold_triple))
        return True

    settled = await adjudicate_borderline_edges(
        alignment_with_scores([0.55, 0.95]),
        candidate,
        gold,
        TAU_REL,
        TAU_BAND,
        judge,
    )
    assert seen == [('Acme —took over→ Beta', 'Acme —acquired→ Beta')]
    # pair order preserved; borderline pair (0, 0) pinned to 1.0
    assert settled.edge_pair_scores == [1.0, 0.95]
    assert settled.meta['adjudicated_pairs'] == 1


async def test_rejected_borderline_pair_is_dropped():
    candidate, gold = graphs()

    async def judge(candidate_triple: str, gold_triple: str) -> bool:
        return False

    settled = await adjudicate_borderline_edges(
        alignment_with_scores([0.55, 0.95]),
        candidate,
        gold,
        TAU_REL,
        TAU_BAND,
        judge,
    )
    assert settled.edge_mapping == [(1, 1)]
    assert settled.edge_pair_scores == [0.95]


def test_render_triple_reads_naturally():
    candidate, _ = graphs()
    assert render_triple(candidate, 0) == 'Acme —took over→ Beta'
