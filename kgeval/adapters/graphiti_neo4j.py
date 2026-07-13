"""Load a Graphiti-extracted graph from Neo4j into the neutral schema.

Direct Cypher over Graphiti's storage model (``Entity`` nodes joined
by ``RELATES_TO`` fact edges, both namespaced by ``group_id``) keeps
kgeval free of a graphiti-core dependency. Graphiti's own embeddings
are deliberately not read: canonical re-embedding happens at
comparison time (see ``kgeval.graphmodel.embedding``).
"""

import logging
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from kgeval.config import KgevalConfig, load_kgeval_config
from kgeval.graphmodel.schema import KGEdge, KGNode, KGraph

logger = logging.getLogger(__name__)

_NODE_QUERY = """
MATCH (n:Entity {group_id: $group_id})
RETURN n.uuid AS uuid, n.name AS name, n.summary AS summary
"""

_EDGE_QUERY = """
MATCH (a:Entity {group_id: $group_id})
      -[r:RELATES_TO {group_id: $group_id}]->
      (b:Entity {group_id: $group_id})
RETURN a.uuid AS source_uuid, b.uuid AS target_uuid,
       r.name AS name, r.fact AS fact,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at
"""


def build_neo4j_driver(config: KgevalConfig | None = None) -> AsyncDriver:
    """An async driver for the configured Neo4j instance."""
    resolved = config or load_kgeval_config()
    return AsyncGraphDatabase.driver(
        resolved.neo4j_uri,
        auth=(resolved.neo4j_user, resolved.neo4j_password),
    )


def _epoch_millis_or_none(moment: Any) -> int | None:
    """Neo4j temporal values (or datetimes) -> epoch ms int."""
    if moment is None:
        return None
    native = moment.to_native() if hasattr(moment, 'to_native') else moment
    return int(native.timestamp() * 1000)


async def load_group_graph(driver: AsyncDriver, group_id: str) -> KGraph:
    """Flatten one Graphiti group's entities and facts to a KGraph."""
    node_records, _, _ = await driver.execute_query(
        _NODE_QUERY, group_id=group_id
    )
    edge_records, _, _ = await driver.execute_query(
        _EDGE_QUERY, group_id=group_id
    )
    nodes = [
        KGNode(
            id=record['uuid'],
            label=record['name'],
            attrs=(
                {'summary': record['summary']} if record['summary'] else {}
            ),
        )
        for record in node_records
    ]
    edges = [
        KGEdge(
            source_id=record['source_uuid'],
            target_id=record['target_uuid'],
            relation_label=record['name'],
            valid_at=_epoch_millis_or_none(record['valid_at']),
            invalid_at=_epoch_millis_or_none(record['invalid_at']),
            attrs={'fact': record['fact']} if record['fact'] else {},
        )
        for record in edge_records
    ]
    logger.info(
        'loaded group %r: %d nodes, %d edges',
        group_id,
        len(nodes),
        len(edges),
    )
    return KGraph(graph_id=group_id, nodes=nodes, edges=edges)
