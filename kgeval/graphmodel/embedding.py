"""Canonical re-embedding of graphs at comparison time.

Both graphs in a comparison MUST pass through the same encoder;
embeddings produced by the extraction system (e.g. Graphiti's own)
are deliberately discarded, because comparing heterogeneous embedding
spaces injects noise unrelated to extraction quality.
"""

import logging

from sentence_transformers import SentenceTransformer

from kgeval.config import load_kgeval_config
from kgeval.graphmodel.schema import KGraph

logger = logging.getLogger(__name__)


class CanonicalEncoder:
    """One encoder applied to every node and relation label.

    A pre-built model is injectable for tests; otherwise the
    configured sentence-transformers model is loaded lazily on first
    use (loading downloads weights on a cold cache).
    """

    def __init__(
        self,
        model_name: str | None = None,
        model: SentenceTransformer | None = None,
    ) -> None:
        self._model_name = model_name or load_kgeval_config().encoder_model
        self._model = model

    def _ensure_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info('loading encoder %s', self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Batch-encode texts into unit-normalized vectors."""
        if not texts:
            return []
        rows = self._ensure_model().encode(texts, normalize_embeddings=True)
        return [[float(value) for value in row] for row in rows]

    def embed_graph(self, graph: KGraph) -> KGraph:
        """A copy of the graph with node labels and edge relation
        labels embedded (two batched calls)."""
        node_vectors = self.encode([node.label for node in graph.nodes])
        edge_vectors = self.encode(
            [edge.relation_label for edge in graph.edges]
        )
        return KGraph(
            graph_id=graph.graph_id,
            nodes=[
                node.model_copy(update={'embedding': vector})
                for node, vector in zip(graph.nodes, node_vectors)
            ],
            edges=[
                edge.model_copy(update={'embedding': vector})
                for edge, vector in zip(graph.edges, edge_vectors)
            ],
        )
