"""CanonicalEncoder: batching behavior over a fake model."""

from kgeval.graphmodel.embedding import CanonicalEncoder
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph


class FakeSentenceTransformer:
    """Deterministic vectors; records each batch it receives."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def encode(self, texts, normalize_embeddings=False):
        self.batches.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]


def build_graph() -> KGraph:
    return KGraph(
        graph_id='g',
        nodes=[
            KGNode(id='a', label='Acme'),
            KGNode(id='b', label='Beta Corp'),
        ],
        edges=[
            KGEdge(source_id='a', target_id='b', relation_label='acquired')
        ],
    )


def test_embed_graph_batches_nodes_and_edges_separately():
    fake = FakeSentenceTransformer()
    encoder = CanonicalEncoder(model=fake)
    embedded = encoder.embed_graph(build_graph())
    assert fake.batches == [['Acme', 'Beta Corp'], ['acquired']]
    assert embedded.nodes[0].embedding == [4.0, 1.0]
    assert embedded.edges[0].embedding == [8.0, 1.0]


def test_embed_graph_returns_a_copy():
    original = build_graph()
    CanonicalEncoder(model=FakeSentenceTransformer()).embed_graph(original)
    assert original.nodes[0].embedding is None
    assert original.edges[0].embedding is None


def test_empty_graph_needs_no_model_calls():
    fake = FakeSentenceTransformer()
    encoder = CanonicalEncoder(model=fake)
    embedded = encoder.embed_graph(
        KGraph(graph_id='empty', nodes=[], edges=[])
    )
    assert embedded.nodes == [] and embedded.edges == []
    assert fake.batches == []
