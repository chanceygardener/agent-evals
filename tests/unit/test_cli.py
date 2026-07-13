"""CLI surface over a faked comparison pipeline."""

from pathlib import Path

from typer.testing import CliRunner

import kgeval
import kgeval.cli.main as cli_module
from kgeval.align.base import Alignment
from kgeval.cli.main import app
from kgeval.experiments.compare import ComparisonReport
from kgeval.scoring.decomposed import (
    GraphComparisonScores,
    PrecisionRecallF1,
)

runner = CliRunner()

FIXTURE = (
    Path(__file__).resolve().parents[2] / 'fixtures' / 'gold' / 'toy_acme.yaml'
)


def canned_report() -> ComparisonReport:
    prf = PrecisionRecallF1(precision=0.5, recall=0.25, f1=1 / 3)
    return ComparisonReport(
        candidate_graph_id='group-x',
        gold_graph_id='gold__toy_acme',
        aligner_name='smatch',
        scores=GraphComparisonScores(
            entity=prf,
            relation=prf,
            triple=prf,
            mapped_nodes=3,
            candidate_nodes=6,
            gold_nodes=6,
            mapped_edges=2,
            candidate_edges=4,
            gold_edges=7,
        ),
        alignment=Alignment(
            node_mapping={},
            node_pair_scores={},
            edge_mapping=[],
            edge_pair_scores=[],
            aligner_name='smatch',
        ),
    )


def test_version_command():
    result = runner.invoke(app, ['version'])
    assert result.exit_code == 0
    assert kgeval.__version__ in result.output


def test_compare_command_renders_scores(monkeypatch):
    captured: dict = {}

    async def fake_run_comparison(candidate, gold, aligner, **kwargs):
        captured.update(
            candidate=candidate,
            gold=gold,
            aligner=aligner,
            run_id=kwargs.get('experiment_run_id'),
            tau_node=kwargs['config'].tau_node,
        )
        return canned_report()

    monkeypatch.setattr(cli_module, 'run_comparison', fake_run_comparison)
    result = runner.invoke(
        app,
        [
            'compare',
            '--candidate',
            'group-x',
            '--gold',
            str(FIXTURE),
            '--aligner',
            'smatch',
            '--tau-node',
            '0.7',
            '--run-id',
            'demo-1',
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured['candidate'] == 'group-x'
    assert captured['run_id'] == 'demo-1'
    assert captured['tau_node'] == 0.7  # override reached the config
    assert 'entity' in result.output
    assert '0.333' in result.output
    assert 'edges mapped 2/4' in result.output


def test_compare_rejects_missing_gold_file():
    result = runner.invoke(
        app,
        ['compare', '--candidate', 'g', '--gold', '/nope/missing.yaml'],
    )
    assert result.exit_code != 0
