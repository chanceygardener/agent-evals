"""CLI dataset/ablate/report commands over fakes."""

from pathlib import Path

from typer.testing import CliRunner

import kgeval.cli.main as cli_module
from kgeval.cli.main import app
from kgeval.experiments.ablate import AblationReport, ConditionResult
from kgeval.experiments.report import CorrelationRow, RunReport

runner = CliRunner()

DATASET_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / 'fixtures'
    / 'datasets'
    / 'toy_risk_dataset.yaml'
)


def test_dataset_push_command(monkeypatch):
    pushed: list = []
    monkeypatch.setattr(
        cli_module,
        'push_dataset',
        lambda definition: pushed.append(definition),
    )
    result = runner.invoke(
        app, ['dataset', 'push', '--file', str(DATASET_FIXTURE)]
    )
    assert result.exit_code == 0, result.output
    assert pushed[0].name == 'toy-risk'
    assert "pushed dataset 'toy-risk' (2 items)" in result.output


def test_ablate_command_defaults_to_target_conditions(monkeypatch):
    class RunOnlyTarget:
        name = 'fake'
        conditions = ['kg_grounded', 'vector_only']

        async def run(self, condition, payload, session_id): ...

    captured: dict = {}

    async def fake_run_ablation(target, dataset, conditions, run_id):
        captured.update(
            target=target,
            dataset=dataset,
            conditions=conditions,
            run_id=run_id,
        )
        return AblationReport(
            dataset_name=dataset,
            experiment_run_id=run_id,
            conditions=[
                ConditionResult(
                    condition='kg_grounded',
                    item_scores={},
                    mean_scores={'finding_f1': 0.8},
                ),
                ConditionResult(
                    condition='vector_only',
                    item_scores={},
                    mean_scores={'finding_f1': 0.6},
                ),
            ],
            deltas={'finding_f1': 0.2},
        )

    monkeypatch.setattr(
        cli_module, 'resolve_target', lambda spec: RunOnlyTarget()
    )
    monkeypatch.setattr(cli_module, 'run_ablation', fake_run_ablation)
    result = runner.invoke(
        app,
        [
            'ablate',
            '--target',
            'fake',
            '--dataset',
            'toy-risk',
            '--run-id',
            'exp-9',
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured['conditions'] == ['kg_grounded', 'vector_only']
    assert captured['run_id'] == 'exp-9'
    assert 'finding_f1' in result.output
    assert '+0.200' in result.output


def test_report_command_renders_correlations(monkeypatch):
    monkeypatch.setattr(
        cli_module,
        'build_run_report',
        lambda run_id: RunReport(
            experiment_run_id=run_id,
            intrinsic_means={'intrinsic/triple_f1': 0.7},
            extrinsic_means={'extrinsic/finding_f1[kg]': 0.8},
            correlations=[
                CorrelationRow(
                    intrinsic_metric='intrinsic/triple_f1',
                    extrinsic_metric='extrinsic/finding_f1[kg]',
                    pearson=0.91,
                    spearman=0.85,
                    observations=6,
                )
            ],
        ),
    )
    result = runner.invoke(app, ['report', '--run-id', 'exp-9'])
    assert result.exit_code == 0, result.output
    assert '+0.910' in result.output
    assert 'intrinsic/triple_f1' in result.output


def test_report_command_explains_missing_pairs(monkeypatch):
    monkeypatch.setattr(
        cli_module,
        'build_run_report',
        lambda run_id: RunReport(experiment_run_id=run_id),
    )
    result = runner.invoke(app, ['report', '--run-id', 'empty'])
    assert result.exit_code == 0
    assert 'enough pair_keys' in result.output
