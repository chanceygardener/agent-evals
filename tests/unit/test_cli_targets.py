"""CLI ingest/retrieve/perturb/targets over the fixture target."""

from typer.testing import CliRunner

import kgeval.cli.main as cli_module
from fixture_target import build_target
from kgeval.cli.main import app

runner = CliRunner()


def test_ingest_command(tmp_path, monkeypatch):
    target = build_target()
    monkeypatch.setattr(cli_module, 'resolve_target', lambda spec: target)
    document = tmp_path / 'notice.txt'
    document.write_text('a risk notice', encoding='utf-8')
    result = runner.invoke(
        app,
        [
            'ingest',
            '--target',
            'fixture',
            '--file',
            str(document),
            '--group-id',
            'forced-group',
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'forced-group' in result.output
    assert target.ingest_calls[0]['document_title'] == 'notice'
    assert target.ingest_calls[0]['group_id_override'] == 'forced-group'


def test_retrieve_command(monkeypatch):
    monkeypatch.setattr(
        cli_module, 'resolve_target', lambda spec: build_target()
    )
    result = runner.invoke(
        app,
        [
            'retrieve',
            '--target',
            'fixture',
            '--query',
            'covenant breach',
            '--mode',
            'only-mode',
        ],
    )
    assert result.exit_code == 0, result.output
    assert '[only-mode] result for covenant breach' in result.output
    assert '1 passages' in result.output


def test_retrieve_rejects_incapable_target(monkeypatch):
    class RunOnly:
        name = 'run-only'
        conditions = ['x']

    monkeypatch.setattr(cli_module, 'resolve_target', lambda spec: RunOnly())
    result = runner.invoke(
        app,
        ['retrieve', '--target', 'x', '--query', 'q', '--mode', 'm'],
    )
    assert result.exit_code != 0
    assert 'does not support retrieve' in result.output


def test_perturb_command(tmp_path, monkeypatch):
    target = build_target()
    monkeypatch.setattr(cli_module, 'resolve_target', lambda spec: target)
    captured: dict = {}

    async def fake_run_self_consistency(resolved, **kwargs):
        from kgeval.experiments.perturb import (
            SelfConsistencyMetric,
            SelfConsistencyReport,
        )

        captured.update(kwargs, target=resolved)
        return SelfConsistencyReport(
            document_title=kwargs['document_title'],
            runs=kwargs['n'],
            group_ids=['g1', 'g2'],
            metrics={
                'entity_f1': SelfConsistencyMetric(
                    mean=0.9, std=0.05, minimum=0.8
                )
            },
            experiment_run_id='rid',
        )

    monkeypatch.setattr(
        cli_module, 'run_self_consistency', fake_run_self_consistency
    )
    document = tmp_path / 'doc.txt'
    document.write_text('content', encoding='utf-8')
    result = runner.invoke(
        app,
        ['perturb', '--target', 'fixture', '--file', str(document)],
    )
    assert result.exit_code == 0, result.output
    assert captured['n'] == 3 and captured['target'] is target
    assert 'entity_f1' in result.output
    assert 'g1, g2' in result.output


def test_targets_list_reads_entry_points(monkeypatch):
    monkeypatch.setattr(
        cli_module,
        'installed_target_names',
        lambda: ['kg-assistant', 'kgrisk-risk-analysis'],
    )
    result = runner.invoke(app, ['targets', 'list'])
    assert result.exit_code == 0
    assert 'kg-assistant' in result.output
    assert 'kgrisk-risk-analysis' in result.output
