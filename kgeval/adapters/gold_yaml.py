"""Gold-graph authoring format (YAML) and its loader.

Gold graphs are hand-authored references a candidate extraction is
scored against. The format keeps authoring friction low: node ids are
short slugs, edges reference them by slug, timestamps are epoch
milliseconds, and ``anchor_id`` marks entities with canonical
resolvable identifiers (the anchor-matching safeguard requires exact
anchor equality during alignment).
"""

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph

logger = logging.getLogger(__name__)


class GoldNodeSpec(BaseModel):
    """One authored entity."""

    id: str
    label: str
    anchor_id: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)


class GoldEdgeSpec(BaseModel):
    """One authored fact edge (endpoints are node ids)."""

    source: str
    target: str
    relation: str
    valid_at_ms: int | None = None
    invalid_at_ms: int | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)


class GoldGraphDocument(BaseModel):
    """Top-level authored document."""

    version: int = 1
    graph_id: str
    description: str | None = None
    nodes: list[GoldNodeSpec]
    edges: list[GoldEdgeSpec]

    def to_kgraph(self) -> KGraph:
        """Flatten to the neutral schema (validates references)."""
        return KGraph(
            graph_id=self.graph_id,
            nodes=[
                KGNode(
                    id=node.id,
                    label=node.label,
                    anchor_id=node.anchor_id,
                    attrs=node.attrs,
                )
                for node in self.nodes
            ],
            edges=[
                KGEdge(
                    source_id=edge.source,
                    target_id=edge.target,
                    relation_label=edge.relation,
                    valid_at=edge.valid_at_ms,
                    invalid_at=edge.invalid_at_ms,
                    attrs=edge.attrs,
                )
                for edge in self.edges
            ],
        )


def load_gold_graph(path: Path) -> KGraph:
    """Parse and validate one gold-graph YAML file."""
    document = GoldGraphDocument.model_validate(
        yaml.safe_load(path.read_text(encoding='utf-8'))
    )
    graph = document.to_kgraph()
    logger.info(
        'loaded gold graph %r from %s: %d nodes, %d edges',
        graph.graph_id,
        path,
        len(graph.nodes),
        len(graph.edges),
    )
    return graph
