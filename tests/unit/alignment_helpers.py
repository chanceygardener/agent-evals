"""Hand-built graphs with controlled embeddings for aligner tests.

Embeddings are small unit-ish vectors: synonyms are near-parallel
(cosine ~0.98), distinct concepts orthogonal — so expected optimal
alignments are known by construction and no encoder model is needed.
"""

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph

ACME = [1.0, 0.0, 0.0, 0.0]
ACME_SYNONYM = [0.98, 0.199, 0.0, 0.0]
BETA = [0.0, 1.0, 0.0, 0.0]
BETA_SYNONYM = [0.199, 0.98, 0.0, 0.0]
GAMMA = [0.0, 0.0, 1.0, 0.0]
GAMMA_SYNONYM = [0.0, 0.199, 0.98, 0.0]
UNRELATED = [0.0, 0.0, 0.0, 1.0]

ACQUIRED = [1.0, 0.0, 0.0]
ACQUIRED_SYNONYM = [0.98, 0.199, 0.0]
SUPPLIES = [0.0, 1.0, 0.0]
SUPPLIES_SYNONYM = [0.199, 0.98, 0.0]


def build_gold() -> KGraph:
    """Acme -acquired-> Beta -supplies-> Gamma."""
    return KGraph(
        graph_id='gold',
        nodes=[
            KGNode(id='g_acme', label='Acme', embedding=ACME),
            KGNode(id='g_beta', label='Beta', embedding=BETA),
            KGNode(id='g_gamma', label='Gamma', embedding=GAMMA),
        ],
        edges=[
            KGEdge(
                source_id='g_acme',
                target_id='g_beta',
                relation_label='acquired',
                embedding=ACQUIRED,
            ),
            KGEdge(
                source_id='g_beta',
                target_id='g_gamma',
                relation_label='supplies',
                embedding=SUPPLIES,
            ),
        ],
    )


def build_candidate(reverse_node_order: bool = False) -> KGraph:
    """Same story, paraphrased labels/relations, different ids."""
    nodes = [
        KGNode(id='c1', label='Acme Inc', embedding=ACME_SYNONYM),
        KGNode(id='c2', label='Beta Corp', embedding=BETA_SYNONYM),
        KGNode(id='c3', label='Gamma LLC', embedding=GAMMA_SYNONYM),
    ]
    if reverse_node_order:
        nodes = list(reversed(nodes))
    return KGraph(
        graph_id='candidate',
        nodes=nodes,
        edges=[
            KGEdge(
                source_id='c1',
                target_id='c2',
                relation_label='purchased',
                embedding=ACQUIRED_SYNONYM,
            ),
            KGEdge(
                source_id='c2',
                target_id='c3',
                relation_label='ships to',
                embedding=SUPPLIES_SYNONYM,
            ),
        ],
    )


EXPECTED_NODE_MAPPING = {'c1': 'g_acme', 'c2': 'g_beta', 'c3': 'g_gamma'}


def assert_recovers_story(alignment: Alignment) -> None:
    """Backend-agnostic check consumed identically for both aligners."""
    assert alignment.node_mapping == EXPECTED_NODE_MAPPING
    assert len(alignment.edge_mapping) == 2
    assert all(score > 0.9 for score in alignment.edge_pair_scores)
    assert all(score > 0.9 for score in alignment.node_pair_scores.values())
