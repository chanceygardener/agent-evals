"""Ablation loop over a fake dataset and fake SupportsRun target."""

from contextlib import contextmanager

import pytest

import kgeval.experiments.ablate as ablate_module
from kgeval.experiments.ablate import (
    finding_overlap_scores,
    run_ablation,
)
from kgeval.targets.protocol import TargetRunResult

EXPECTED = {
    'overall_severity': 'high',
    'findings': [
        {'guideline_refs': ['0'], 'severity': 'high'},
        {'guideline_refs': ['1'], 'severity': 'medium'},
    ],
}


class FakeItem:
    def __init__(self, item_id, expected_output, pair_key):
        self.id = item_id
        self.input = {'documents': [], 'question': item_id}
        self.expected_output = expected_output
        self.metadata = {'pair_key': pair_key}
        self.run_names: list[str] = []

    @contextmanager
    def run(self, run_name):
        self.run_names.append(run_name)
        yield type('Span', (), {'trace_id': f'trace-{run_name}'})()


class FakeDataset:
    def __init__(self, items):
        self.items = items


class ConditionSensitiveTarget:
    """kg_grounded finds both risks; vector_only finds one."""

    name = 'fake'
    conditions = ['kg_grounded', 'vector_only']

    async def run(self, condition, payload, session_id):
        refs = ['0', '1'] if condition == 'kg_grounded' else ['0']
        return TargetRunResult(
            output={
                'overall_severity': 'high',
                'findings': [
                    {'guideline_refs': [ref], 'severity': 'high'}
                    for ref in refs
                ],
            },
            latency_ms=5,
        )


def test_finding_overlap_hand_computed():
    predicted = {
        'overall_severity': 'high',
        'findings': [{'guideline_refs': ['0', '9'], 'severity': 'high'}],
    }
    scores = finding_overlap_scores(EXPECTED, predicted)
    assert scores['finding_precision'] == pytest.approx(0.5)
    assert scores['finding_recall'] == pytest.approx(0.5)
    assert scores['severity_accuracy'] == 1.0


def test_empty_expectations_reward_empty_predictions():
    scores = finding_overlap_scores({'findings': []}, {'findings': []})
    assert scores['finding_precision'] == 1.0
    assert scores['finding_recall'] == 1.0


async def test_ablation_compares_conditions(monkeypatch):
    recorded: list[dict] = []
    monkeypatch.setattr(
        ablate_module,
        'record_metric_score',
        lambda name, value, **kwargs: recorded.append(
            {'name': name, 'value': value, **kwargs}
        ),
    )
    item = FakeItem('covenant-breach', EXPECTED, pair_key='group-1')
    report = await run_ablation(
        ConditionSensitiveTarget(),
        'toy-risk',
        ['kg_grounded', 'vector_only'],
        experiment_run_id='exp-1',
        dataset_provider=lambda name: FakeDataset([item]),
    )
    assert item.run_names == ['exp-1:kg_grounded', 'exp-1:vector_only']
    kg, vec = report.conditions
    assert kg.mean_scores['finding_recall'] == pytest.approx(1.0)
    assert vec.mean_scores['finding_recall'] == pytest.approx(0.5)
    # the ablation delta: kg-grounded recovers more expected findings
    assert report.deltas['finding_recall'] == pytest.approx(0.5)

    extrinsic = [
        entry
        for entry in recorded
        if entry['name'] == 'extrinsic/finding_recall'
    ]
    assert len(extrinsic) == 2
    assert all(
        entry['metadata']['pair_key'] == 'group-1' for entry in extrinsic
    )
    assert all(entry['experiment_run_id'] == 'exp-1' for entry in extrinsic)
    assert extrinsic[0]['trace_id'] == 'trace-exp-1:kg_grounded'
