"""Fused Gromov-Wasserstein aligner via POT.

Treats each graph as a metric-measure space (nodes + pairwise
structural distances) and solves for a soft coupling that jointly
lines up node features (label embeddings) and relational structure —
no combinatorial search. ``alpha`` trades the two off: POT minimizes
(1 - alpha) * <T, M> + alpha * GW(C1, C2, T), so alpha -> 0 is pure
label matching and alpha -> 1 pure structure matching.

The structure matrices are v1 (undirected shortest-path hop
distances, normalized; disconnected pairs get a constant penalty) and
deliberately pluggable — relation-aware distances are a documented
follow-up.
"""

import logging
from collections import deque

import numpy as np
import ot

from kgeval.align.base import Alignment
from kgeval.align.similarity import (
    anchor_violation_mask,
    match_edges_under_mapping,
    node_similarity_matrix,
    relation_similarity_matrix,
)
from kgeval.graphmodel.schema import KGraph

logger = logging.getLogger(__name__)

_ANCHOR_VIOLATION_COST = 10.0
_DISCONNECTED_DISTANCE = 2.0


def _structure_matrix(graph: KGraph) -> np.ndarray:
    """Normalized undirected hop-distance matrix."""
    n = len(graph.nodes)
    index = {node.id: i for i, node in enumerate(graph.nodes)}
    adjacency: list[set[int]] = [set() for _ in range(n)]
    for edge in graph.edges:
        source, target = index[edge.source_id], index[edge.target_id]
        adjacency[source].add(target)
        adjacency[target].add(source)
    distances = np.full((n, n), np.inf)
    for start in range(n):
        distances[start, start] = 0.0
        queue = deque([start])
        while queue:
            here = queue.popleft()
            for neighbor in adjacency[here]:
                if np.isinf(distances[start, neighbor]):
                    distances[start, neighbor] = distances[start, here] + 1.0
                    queue.append(neighbor)
    finite = distances[np.isfinite(distances)]
    max_hops = float(finite.max()) if finite.size else 1.0
    if max_hops <= 0.0:
        max_hops = 1.0
    distances = distances / max_hops
    distances[np.isinf(distances)] = _DISCONNECTED_DISTANCE
    return distances


class FGWAligner:
    """Optimal-transport aligner; scales past hill-climbing."""

    def __init__(
        self,
        alpha: float = 0.5,
        tau_node: float = 0.5,
        tau_rel: float = 0.5,
        strict_anchor: bool = True,
    ) -> None:
        self._alpha = alpha
        self._tau_node = tau_node
        self._tau_rel = tau_rel
        self._strict_anchor = strict_anchor

    def align(self, candidate: KGraph, gold: KGraph) -> Alignment:
        node_similarities = node_similarity_matrix(
            candidate, gold, self._tau_node, self._strict_anchor
        )
        relation_similarities = relation_similarity_matrix(
            candidate.edges, gold.edges, self._tau_rel
        )
        n_candidate, n_gold = len(candidate.nodes), len(gold.nodes)
        if n_candidate == 0 or n_gold == 0:
            return self._empty_alignment()

        feature_cost = 1.0 - node_similarities
        feature_cost[
            anchor_violation_mask(candidate, gold, self._strict_anchor)
        ] = _ANCHOR_VIOLATION_COST
        transport = ot.gromov.fused_gromov_wasserstein(
            feature_cost,
            _structure_matrix(candidate),
            _structure_matrix(gold),
            ot.unif(n_candidate),
            ot.unif(n_gold),
            loss_fun='square_loss',
            alpha=self._alpha,
        )
        mapping = self._harden(transport, node_similarities)
        mapping_by_ids = {
            candidate.nodes[i].id: gold.nodes[j].id for i, j in mapping.items()
        }
        matching = match_edges_under_mapping(
            candidate,
            gold,
            mapping_by_ids,
            node_similarities,
            relation_similarities,
        )
        return Alignment(
            node_mapping=mapping_by_ids,
            node_pair_scores={
                candidate.nodes[i].id: float(node_similarities[i, j])
                for i, j in mapping.items()
            },
            edge_mapping=matching.pairs,
            edge_pair_scores=matching.relation_scores,
            aligner_name='fgw',
            meta={
                'alpha': self._alpha,
                'tau_node': self._tau_node,
                'tau_rel': self._tau_rel,
                'transported_mass': float(transport.sum()),
            },
        )

    @staticmethod
    def _harden(
        transport: np.ndarray, node_similarities: np.ndarray
    ) -> dict[int, int]:
        """Soft coupling -> injective partial mapping.

        Accept a candidate row's argmax column only when it carries
        meaningfully more than diffuse mass (half the uniform share)
        and the pair is admissible (non-zero thresholded similarity);
        column conflicts resolve toward the larger transported mass.
        """
        n_candidate, n_gold = transport.shape
        mass_floor = 1.0 / (2.0 * max(n_candidate, n_gold))
        claims: dict[int, tuple[int, float]] = {}
        for i in range(n_candidate):
            j = int(np.argmax(transport[i]))
            mass = float(transport[i, j])
            if mass <= mass_floor:
                continue
            if node_similarities[i, j] <= 0.0:
                continue
            incumbent = claims.get(j)
            if incumbent is None or mass > incumbent[1]:
                claims[j] = (i, mass)
        return {i: j for j, (i, _) in claims.items()}

    @staticmethod
    def _empty_alignment() -> Alignment:
        return Alignment(
            node_mapping={},
            node_pair_scores={},
            edge_mapping=[],
            edge_pair_scores=[],
            aligner_name='fgw',
        )
