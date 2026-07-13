"""Dataset definitions and Langfuse push over a fake client."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from kgeval.datasets.definitions import (
    DatasetDefinition,
    load_dataset_definition,
)
from kgeval.datasets.langfuse_datasets import push_dataset

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / 'fixtures'
    / 'datasets'
    / 'toy_risk_dataset.yaml'
)


class FakeLangfuseClient:
    def __init__(self):
        self.datasets: list[dict] = []
        self.items: list[dict] = []

    def create_dataset(self, name, description=None):
        self.datasets.append({'name': name, 'description': description})

    def create_dataset_item(self, dataset_name, **kwargs):
        self.items.append({'dataset_name': dataset_name, **kwargs})


def test_toy_dataset_fixture_loads():
    definition = load_dataset_definition(FIXTURE)
    assert definition.name == 'toy-risk'
    assert [item.item_id for item in definition.items] == [
        'covenant-breach',
        'no-risk-baseline',
    ]
    breach = definition.items[0]
    assert breach.metadata['pair_key'] == 'ground_truth'
    assert breach.expected_output['overall_severity'] == 'high'
    assert breach.input['guidelines']['domain'] == (
        'credit-covenant-monitoring'
    )


def test_duplicate_item_ids_rejected():
    with pytest.raises(ValidationError, match='duplicate item_ids'):
        DatasetDefinition(
            name='bad',
            items=[
                {'item_id': 'a', 'input': {}},
                {'item_id': 'a', 'input': {}},
            ],
        )


def test_push_dataset_creates_dataset_and_items():
    client = FakeLangfuseClient()
    push_dataset(load_dataset_definition(FIXTURE), client=client)
    assert client.datasets[0]['name'] == 'toy-risk'
    assert len(client.items) == 2
    assert client.items[0]['id'] == 'covenant-breach'
    assert client.items[0]['metadata'] == {'pair_key': 'ground_truth'}


def test_push_without_langfuse_raises_clearly(monkeypatch):
    import kgeval.datasets.langfuse_datasets as module

    monkeypatch.setattr(module, 'initialize_langfuse', lambda: None)
    with pytest.raises(RuntimeError, match='needs Langfuse'):
        push_dataset(load_dataset_definition(FIXTURE))
