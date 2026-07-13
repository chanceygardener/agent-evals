"""Gold YAML loader: fixture round-trip and referential validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from kgeval.adapters.gold_yaml import GoldGraphDocument, load_gold_graph

FIXTURE = (
    Path(__file__).resolve().parents[2] / 'fixtures' / 'gold' / 'toy_acme.yaml'
)


def test_toy_fixture_loads():
    graph = load_gold_graph(FIXTURE)
    assert graph.graph_id == 'gold__toy_acme'
    assert len(graph.nodes) == 6
    assert len(graph.edges) == 7
    anchored = [n for n in graph.nodes if n.anchor_id]
    assert [n.label for n in anchored] == ['Acme Industrial']
    breach = next(e for e in graph.edges if e.relation_label == 'breached')
    assert breach.valid_at == 1743465600000


def test_edge_to_unknown_node_is_rejected():
    document = {
        'graph_id': 'bad',
        'nodes': [{'id': 'a', 'label': 'A'}],
        'edges': [{'source': 'a', 'target': 'ghost', 'relation': 'r'}],
    }
    with pytest.raises(ValidationError, match='unknown node'):
        GoldGraphDocument.model_validate(document).to_kgraph()


def test_duplicate_node_ids_are_rejected():
    document = {
        'graph_id': 'bad',
        'nodes': [
            {'id': 'a', 'label': 'A'},
            {'id': 'a', 'label': 'A again'},
        ],
        'edges': [],
    }
    with pytest.raises(ValidationError, match='duplicate node ids'):
        GoldGraphDocument.model_validate(document).to_kgraph()
