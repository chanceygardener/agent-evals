"""Similarity matrices shared by every aligner backend.

Includes the anchor-matching safeguard: when a gold node carries a
canonical identifier (``anchor_id``), embedding proximity alone can
never buy a mapping onto it — exact anchor equality is required
(optionally relaxed to exact label match via ``strict_anchor=False``).
This guards against the documented failure mode where soft metrics
reward superficially similar impostors on exactly the entities that
matter most downstream.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from kgeval.graphmodel.schema import KGEdge, KGraph

_MIN_TRIPLE_WEIGHT = 1e-9


def _embedding_matrix(items: list, kind: str) -> np.ndarray:
    vectors = []
    for item in items:
        if item.embedding is None:
            raise ValueError(
                f'{kind} {getattr(item, "id", item)!r} has no '
                'embedding; run CanonicalEncoder.embed_graph first'
            )
        vectors.append(item.embedding)
    return np.asarray(vectors, dtype=float)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity, clipped to [0, 1].

    Encoder output is unit-normalized, but re-normalize defensively
    so hand-built test vectors behave identically.
    """
    a_unit = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_unit = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.clip(a_unit @ b_unit.T, 0.0, 1.0)


def node_similarity_matrix(
    candidate: KGraph,
    gold: KGraph,
    tau_node: float,
    strict_anchor: bool = True,
) -> np.ndarray:
    """(n_candidate, n_gold) node similarities.

    Cosine similarity thresholded at ``tau_node`` (sub-threshold
    entries are zeroed), then anchor rules applied per anchored gold
    node: matching anchors force 1.0; anything else forces 0.0,
    except that ``strict_anchor=False`` lets an exact
    (case-insensitive) label match through at 1.0 for candidates
    without anchors of their own.
    """
    if not candidate.nodes or not gold.nodes:
        return np.zeros((len(candidate.nodes), len(gold.nodes)))
    similarities = cosine_matrix(
        _embedding_matrix(candidate.nodes, 'node'),
        _embedding_matrix(gold.nodes, 'node'),
    )
    similarities[similarities < tau_node] = 0.0
    for j, gold_node in enumerate(gold.nodes):
        if gold_node.anchor_id is None:
            continue
        for i, candidate_node in enumerate(candidate.nodes):
            if candidate_node.anchor_id == gold_node.anchor_id:
                similarities[i, j] = 1.0
            elif not strict_anchor and (
                candidate_node.anchor_id is None
                and candidate_node.label.casefold()
                == gold_node.label.casefold()
            ):
                similarities[i, j] = 1.0
            else:
                similarities[i, j] = 0.0
    return similarities


def anchor_violation_mask(
    candidate: KGraph, gold: KGraph, strict_anchor: bool = True
) -> np.ndarray:
    """Boolean (n_candidate, n_gold): pairs forbidden by anchors."""
    mask = np.zeros((len(candidate.nodes), len(gold.nodes)), dtype=bool)
    for j, gold_node in enumerate(gold.nodes):
        if gold_node.anchor_id is None:
            continue
        for i, candidate_node in enumerate(candidate.nodes):
            anchors_match = candidate_node.anchor_id == gold_node.anchor_id
            label_fallback = (
                not strict_anchor
                and candidate_node.anchor_id is None
                and candidate_node.label.casefold()
                == gold_node.label.casefold()
            )
            mask[i, j] = not (anchors_match or label_fallback)
    return mask


def relation_similarity_matrix(
    candidate_edges: list[KGEdge],
    gold_edges: list[KGEdge],
    tau_rel: float,
) -> np.ndarray:
    """(n_candidate_edges, n_gold_edges) relation-label similarities,
    thresholded at ``tau_rel`` — the soft treatment of relation
    labels that plain S²Match lacks."""
    if not candidate_edges or not gold_edges:
        return np.zeros((len(candidate_edges), len(gold_edges)))
    similarities = cosine_matrix(
        _embedding_matrix(candidate_edges, 'edge'),
        _embedding_matrix(gold_edges, 'edge'),
    )
    similarities[similarities < tau_rel] = 0.0
    return similarities


@dataclass
class EdgeMatching:
    """Maximum-weight edge correspondence under a node mapping."""

    pairs: list[tuple[int, int]]
    relation_scores: list[float]
    triple_weights: list[float]

    @property
    def total_weight(self) -> float:
        return float(sum(self.triple_weights))


def match_edges_under_mapping(
    candidate: KGraph,
    gold: KGraph,
    node_mapping: dict[str, str],
    node_similarities: np.ndarray,
    relation_similarities: np.ndarray,
) -> EdgeMatching:
    """Best injective edge pairing consistent with a node mapping.

    A candidate edge (u, v, r) may pair with gold edge (u', v', r')
    only when the mapping sends u to u' and v to v' and the relation
    similarity is above threshold; pair weight is the triple product
    s(u,u') * s(v,v') * s(r,r'). Solved exactly as a rectangular
    assignment problem.
    """
    if not candidate.edges or not gold.edges:
        return EdgeMatching([], [], [])
    candidate_index = {node.id: i for i, node in enumerate(candidate.nodes)}
    gold_index = {node.id: j for j, node in enumerate(gold.nodes)}
    weights = np.zeros((len(candidate.edges), len(gold.edges)))
    for i, candidate_edge in enumerate(candidate.edges):
        mapped_source = node_mapping.get(candidate_edge.source_id)
        mapped_target = node_mapping.get(candidate_edge.target_id)
        if mapped_source is None or mapped_target is None:
            continue
        for j, gold_edge in enumerate(gold.edges):
            if (
                gold_edge.source_id != mapped_source
                or gold_edge.target_id != mapped_target
                or relation_similarities[i, j] <= 0.0
            ):
                continue
            weights[i, j] = (
                node_similarities[
                    candidate_index[candidate_edge.source_id],
                    gold_index[mapped_source],
                ]
                * node_similarities[
                    candidate_index[candidate_edge.target_id],
                    gold_index[mapped_target],
                ]
                * relation_similarities[i, j]
            )
    rows, columns = linear_sum_assignment(weights, maximize=True)
    pairs: list[tuple[int, int]] = []
    relation_scores: list[float] = []
    triple_weights: list[float] = []
    for i, j in zip(rows, columns):
        if weights[i, j] > _MIN_TRIPLE_WEIGHT:
            pairs.append((int(i), int(j)))
            relation_scores.append(float(relation_similarities[i, j]))
            triple_weights.append(float(weights[i, j]))
    return EdgeMatching(pairs, relation_scores, triple_weights)
