"""Aligner interface: every backend produces the same Alignment.

The scoring layer consumes only ``Alignment``, so hill-climbing
(smatch) and optimal-transport (fgw) backends are interchangeable.
"""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from kgeval.config import KgevalConfig, load_kgeval_config
from kgeval.graphmodel.schema import KGraph


class Alignment(BaseModel):
    """A solved correspondence between candidate and gold graphs.

    ``node_mapping`` maps candidate node ids to gold node ids
    (injective, partial); ``edge_mapping`` pairs candidate/gold edge
    indices (into each graph's ``edges`` list).
    """

    node_mapping: dict[str, str]
    node_pair_scores: dict[str, float]
    edge_mapping: list[tuple[int, int]]
    edge_pair_scores: list[float]
    aligner_name: str
    meta: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class GraphAligner(Protocol):
    """Solves correspondence between a candidate and a gold graph."""

    def align(self, candidate: KGraph, gold: KGraph) -> Alignment: ...


def get_aligner(name: str, config: KgevalConfig | None = None) -> GraphAligner:
    """Construct a configured aligner backend by name."""
    # Imports deferred to call time would hide the align-extra
    # requirement; instead import here so a missing extra fails
    # loudly and immediately.
    from kgeval.align.fgw import FGWAligner
    from kgeval.align.smatch_soft import SmatchSoftAligner

    resolved = config or load_kgeval_config()
    match name:
        case 'smatch':
            return SmatchSoftAligner(
                tau_node=resolved.tau_node,
                tau_rel=resolved.tau_rel,
                n_restarts=resolved.smatch_restarts,
                strict_anchor=resolved.strict_anchor,
            )
        case 'fgw':
            return FGWAligner(
                alpha=resolved.fgw_alpha,
                tau_node=resolved.tau_node,
                tau_rel=resolved.tau_rel,
                strict_anchor=resolved.strict_anchor,
            )
        case _:
            raise ValueError(
                f'unknown aligner {name!r}; expected smatch or fgw'
            )
