"""SMATCH-style hill-climbing aligner with soft similarity.

Follows the Smatch recipe (greedy init + restarts + local moves) but
replaces exact matching with embedding similarity on node labels AND
relation labels — the relation-label softening is the extension over
S²Match, which softens node concepts only. Interpretable and exact
enough for small-to-medium graphs; use the FGW backend at scale.
"""

import logging

import numpy as np

from kgeval.align.base import Alignment
from kgeval.align.similarity import (
    match_edges_under_mapping,
    node_similarity_matrix,
    relation_similarity_matrix,
)
from kgeval.graphmodel.schema import KGraph

logger = logging.getLogger(__name__)

_IMPROVEMENT_EPSILON = 1e-9
_MAX_PASSES = 50


class SmatchSoftAligner:
    """Hill-climbing aligner over soft node/relation similarities."""

    def __init__(
        self,
        tau_node: float = 0.5,
        tau_rel: float = 0.5,
        n_restarts: int = 8,
        seed: int = 0,
        strict_anchor: bool = True,
    ) -> None:
        self._tau_node = tau_node
        self._tau_rel = tau_rel
        self._n_restarts = max(1, n_restarts)
        self._seed = seed
        self._strict_anchor = strict_anchor

    def align(self, candidate: KGraph, gold: KGraph) -> Alignment:
        node_similarities = node_similarity_matrix(
            candidate, gold, self._tau_node, self._strict_anchor
        )
        relation_similarities = relation_similarity_matrix(
            candidate.edges, gold.edges, self._tau_rel
        )
        rng = np.random.default_rng(self._seed)
        best_mapping: dict[int, int] = {}
        best_objective = -1.0
        for restart in range(self._n_restarts):
            mapping = self._greedy_initial_mapping(
                node_similarities, rng, perturb=restart > 0
            )
            mapping, objective = self._hill_climb(
                mapping,
                candidate,
                gold,
                node_similarities,
                relation_similarities,
            )
            if objective > best_objective + _IMPROVEMENT_EPSILON:
                best_objective = objective
                best_mapping = mapping
        return self._build_alignment(
            best_mapping,
            best_objective,
            candidate,
            gold,
            node_similarities,
            relation_similarities,
        )

    @staticmethod
    def _greedy_initial_mapping(
        node_similarities: np.ndarray,
        rng: np.random.Generator,
        perturb: bool,
    ) -> dict[int, int]:
        """Injective seed mapping from the similarity matrix.

        Restart 0 uses pure descending-similarity order; later
        restarts multiply by noise so the greedy order (and thus the
        local optimum reached) varies.
        """
        scores = node_similarities.copy()
        if perturb:
            scores = scores * rng.uniform(0.5, 1.0, scores.shape)
        pair_order = np.dstack(
            np.unravel_index(np.argsort(scores, axis=None)[::-1], scores.shape)
        )[0]
        mapping: dict[int, int] = {}
        used_gold: set[int] = set()
        for i, j in pair_order:
            if node_similarities[i, j] <= 0.0:
                break
            if int(i) in mapping or int(j) in used_gold:
                continue
            mapping[int(i)] = int(j)
            used_gold.add(int(j))
        return mapping

    def _objective(
        self,
        mapping: dict[int, int],
        candidate: KGraph,
        gold: KGraph,
        node_similarities: np.ndarray,
        relation_similarities: np.ndarray,
    ) -> float:
        node_score = float(
            sum(node_similarities[i, j] for i, j in mapping.items())
        )
        matching = match_edges_under_mapping(
            candidate,
            gold,
            self._mapping_by_ids(mapping, candidate, gold),
            node_similarities,
            relation_similarities,
        )
        return node_score + matching.total_weight

    @staticmethod
    def _mapping_by_ids(
        mapping: dict[int, int], candidate: KGraph, gold: KGraph
    ) -> dict[str, str]:
        return {
            candidate.nodes[i].id: gold.nodes[j].id for i, j in mapping.items()
        }

    def _hill_climb(
        self,
        mapping: dict[int, int],
        candidate: KGraph,
        gold: KGraph,
        node_similarities: np.ndarray,
        relation_similarities: np.ndarray,
    ) -> tuple[dict[int, int], float]:
        """First-improvement local search: remap or unmap one
        candidate node per move (remapping onto an occupied gold node
        swaps the two images)."""

        def evaluate(m: dict[int, int]) -> float:
            return self._objective(
                m,
                candidate,
                gold,
                node_similarities,
                relation_similarities,
            )

        current_score = evaluate(mapping)
        n_candidate, n_gold = node_similarities.shape
        for _ in range(_MAX_PASSES):
            improved = False
            for i in range(n_candidate):
                move_targets: list[int | None] = [
                    j
                    for j in range(n_gold)
                    if node_similarities[i, j] > 0.0 and mapping.get(i) != j
                ]
                if i in mapping:
                    move_targets.append(None)
                for j in move_targets:
                    trial = dict(mapping)
                    if j is None:
                        del trial[i]
                    else:
                        occupant = next(
                            (
                                other
                                for other, image in trial.items()
                                if image == j
                            ),
                            None,
                        )
                        if occupant is not None:
                            previous_image = trial.get(i)
                            if previous_image is not None:
                                trial[occupant] = previous_image
                            else:
                                del trial[occupant]
                        trial[i] = j
                    trial_score = evaluate(trial)
                    if trial_score > current_score + _IMPROVEMENT_EPSILON:
                        mapping = trial
                        current_score = trial_score
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return mapping, current_score

    def _build_alignment(
        self,
        mapping: dict[int, int],
        objective: float,
        candidate: KGraph,
        gold: KGraph,
        node_similarities: np.ndarray,
        relation_similarities: np.ndarray,
    ) -> Alignment:
        mapping_by_ids = self._mapping_by_ids(mapping, candidate, gold)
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
            aligner_name='smatch',
            meta={
                'objective': objective,
                'restarts': self._n_restarts,
                'seed': self._seed,
                'tau_node': self._tau_node,
                'tau_rel': self._tau_rel,
            },
        )
