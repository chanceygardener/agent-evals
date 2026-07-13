"""Adapter round-trip against a real Neo4j (kg-assistant's compose).

Gated: requires KGEVAL_COMPOSE_TESTS=1 and a reachable Neo4j (the
kg-assistant stack). Writes a tiny Graphiti-shaped subgraph into a
throwaway group_id, loads it back through the adapter, and cleans up.
"""

import os
import uuid

import pytest

from kgeval.adapters.graphiti_neo4j import (
    build_neo4j_driver,
    load_group_graph,
)

pytestmark = [
    pytest.mark.compose,
    pytest.mark.skipif(
        os.environ.get('KGEVAL_COMPOSE_TESTS') != '1',
        reason='set KGEVAL_COMPOSE_TESTS=1 with the compose stack up',
    ),
]


async def test_roundtrip_against_live_neo4j():
    group_id = f'kgeval_test__{uuid.uuid4().hex[:8]}'
    driver = build_neo4j_driver()
    try:
        await driver.execute_query(
            """
            CREATE (a:Entity {uuid: $a_uuid, name: 'Acme',
                              summary: 's', group_id: $gid})
            CREATE (b:Entity {uuid: $b_uuid, name: 'Beta',
                              group_id: $gid})
            CREATE (a)-[:RELATES_TO {group_id: $gid, name: 'ACQUIRED',
                                     fact: 'Acme acquired Beta',
                                     valid_at: datetime(
                                         '2025-01-01T00:00:00Z'
                                     )}]->(b)
            """,
            a_uuid=f'{group_id}-a',
            b_uuid=f'{group_id}-b',
            gid=group_id,
        )
        graph = await load_group_graph(driver, group_id)
        assert {n.label for n in graph.nodes} == {'Acme', 'Beta'}
        assert graph.edges[0].relation_label == 'ACQUIRED'
        assert graph.edges[0].valid_at == 1735689600000
    finally:
        await driver.execute_query(
            'MATCH (n:Entity {group_id: $gid}) DETACH DELETE n',
            gid=group_id,
        )
        await driver.close()
