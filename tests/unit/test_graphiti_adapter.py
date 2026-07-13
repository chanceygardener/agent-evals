"""Graphiti/Neo4j adapter over a fake driver."""

from datetime import UTC, datetime

from kgeval.adapters.graphiti_neo4j import load_group_graph


class FakeNeo4jDateTime:
    """Mimics neo4j.time.DateTime's to_native()."""

    def __init__(self, native: datetime):
        self._native = native

    def to_native(self) -> datetime:
        return self._native


class FakeDriver:
    def __init__(self, node_records, edge_records):
        self._results = [node_records, edge_records]
        self.queries: list[str] = []

    async def execute_query(self, query, **parameters):
        self.queries.append(query)
        return self._results[len(self.queries) - 1], None, None


NODE_RECORDS = [
    {'uuid': 'u1', 'name': 'Acme Industrial', 'summary': 'a company'},
    {'uuid': 'u2', 'name': 'Beta Corp', 'summary': None},
]
EDGE_RECORDS = [
    {
        'source_uuid': 'u1',
        'target_uuid': 'u2',
        'name': 'ACQUIRED',
        'fact': 'Acme Industrial acquired Beta Corp',
        'valid_at': FakeNeo4jDateTime(datetime(2025, 1, 1, tzinfo=UTC)),
        'invalid_at': None,
    },
]


async def test_load_group_graph_flattens_records():
    driver = FakeDriver(NODE_RECORDS, EDGE_RECORDS)
    graph = await load_group_graph(driver, 'ground_truth')
    assert graph.graph_id == 'ground_truth'
    assert [n.label for n in graph.nodes] == [
        'Acme Industrial',
        'Beta Corp',
    ]
    assert graph.nodes[0].attrs == {'summary': 'a company'}
    assert graph.nodes[1].attrs == {}
    edge = graph.edges[0]
    assert (edge.source_id, edge.target_id) == ('u1', 'u2')
    assert edge.relation_label == 'ACQUIRED'
    assert edge.attrs['fact'] == 'Acme Industrial acquired Beta Corp'
    assert edge.valid_at == 1735689600000
    assert edge.invalid_at is None
    assert graph.nodes[0].anchor_id is None  # graphiti has no anchors


async def test_group_id_is_bound_in_both_queries():
    driver = FakeDriver([], [])
    await load_group_graph(driver, 'epistemic__fictional__story')
    assert len(driver.queries) == 2
    assert all('group_id: $group_id' in q for q in driver.queries)
