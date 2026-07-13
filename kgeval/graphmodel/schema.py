"""Neutral KG schema every adapter targets.

Candidate (extracted) and gold (reference) graphs are both flattened
into this shape before comparison, so aligners and scorers never see
backend-specific structures. All timestamps are UNIX epoch
milliseconds as integers.
"""

from typing import Any

from pydantic import BaseModel, Field, model_validator


class KGNode(BaseModel):
    """One entity node.

    ``anchor_id`` is a canonical resolvable identifier (LEI, ticker,
    URI, ...) when one exists; the anchor-matching safeguard requires
    exact anchor equality before soft similarity may contribute.
    """

    id: str
    label: str
    embedding: list[float] | None = None
    source_episode_id: str | None = None
    anchor_id: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)


class KGEdge(BaseModel):
    """One directed fact edge between two nodes."""

    source_id: str
    target_id: str
    relation_label: str
    embedding: list[float] | None = None
    valid_at: int | None = None
    invalid_at: int | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)


class KGraph(BaseModel):
    """A whole graph: nodes plus directed labeled edges."""

    graph_id: str
    nodes: list[KGNode]
    edges: list[KGEdge]

    @model_validator(mode='after')
    def _edges_reference_known_nodes(self) -> 'KGraph':
        node_ids = {node.id for node in self.nodes}
        if len(node_ids) != len(self.nodes):
            raise ValueError(f'graph {self.graph_id!r}: duplicate node ids')
        for edge in self.edges:
            for endpoint in (edge.source_id, edge.target_id):
                if endpoint not in node_ids:
                    raise ValueError(
                        f'graph {self.graph_id!r}: edge '
                        f'{edge.source_id!r}-[{edge.relation_label!r}]->'
                        f'{edge.target_id!r} references unknown node '
                        f'{endpoint!r}'
                    )
        return self

    def node_index(self) -> dict[str, KGNode]:
        """Nodes keyed by id (edges are guaranteed to resolve)."""
        return {node.id: node for node in self.nodes}
