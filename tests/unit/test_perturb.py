"""Self-consistency harness over fakes producing controlled variation."""

import pytest

import kgeval.experiments.perturb as perturb_module
from alignment_helpers import build_candidate, build_gold
from fixture_target import build_target
from kgeval.config import KgevalConfig
from kgeval.experiments.perturb import run_self_consistency
from kgeval.graphmodel.schema import KGraph


class IdentityEncoder:
    """Graphs in these tests already carry embeddings."""

    def embed_graph(self, graph: KGraph) -> KGraph:
        return graph


def degraded_candidate() -> KGraph:
    """The candidate story with its last edge lost."""
    full = build_candidate()
    return full.model_copy(update={'edges': full.edges[:1]})


async def test_identical_extractions_are_perfectly_consistent(
    monkeypatch,
):
    monkeypatch.setattr(
        perturb_module, 'record_metric_score', lambda *a, **k: None
    )
    target = build_target()

    async def loader(group_id: str) -> KGraph:
        return build_gold().model_copy(update={'graph_id': group_id})

    report = await run_self_consistency(
        target,
        document_title='Acme Story',
        content='...',
        n=3,
        aligner_name='smatch',
        config=KgevalConfig(_env_file=None),
        load_graph=loader,
        encoder=IdentityEncoder(),
        experiment_run_id='sc-run',
    )
    assert report.runs == 3
    assert report.group_ids == [
        'perturb__acme-story__sc-run__1',
        'perturb__acme-story__sc-run__2',
        'perturb__acme-story__sc-run__3',
    ]
    assert [
        call['group_id_override'] for call in target.ingest_calls
    ] == report.group_ids
    assert report.metrics['entity_f1'].mean == pytest.approx(1.0)
    assert report.metrics['triple_f1'].std == pytest.approx(0.0)


async def test_varying_extractions_show_up_in_the_numbers(monkeypatch):
    recorded: list[dict] = []
    monkeypatch.setattr(
        perturb_module,
        'record_metric_score',
        lambda name, value, **kwargs: recorded.append(
            {'name': name, 'value': value, **kwargs}
        ),
    )
    graphs = {
        'perturb__doc__vary__1': build_candidate(),
        'perturb__doc__vary__2': degraded_candidate(),
    }

    async def loader(group_id: str) -> KGraph:
        return graphs[group_id]

    report = await run_self_consistency(
        build_target(),
        document_title='doc',
        content='...',
        n=2,
        aligner_name='smatch',
        config=KgevalConfig(_env_file=None),
        load_graph=loader,
        encoder=IdentityEncoder(),
        experiment_run_id='vary',
    )
    # one graph lost an edge: entities still agree, triples cannot
    assert report.metrics['entity_f1'].mean == pytest.approx(1.0)
    assert report.metrics['triple_f1'].mean < 0.9
    names = {entry['name'] for entry in recorded}
    assert 'intrinsic/self_consistency/triple_f1' in names
    assert all(entry['experiment_run_id'] == 'vary' for entry in recorded)


async def test_fewer_than_two_runs_is_rejected():
    with pytest.raises(ValueError, match='at least 2'):
        await run_self_consistency(
            build_target(),
            document_title='doc',
            content='...',
            n=1,
            aligner_name='smatch',
        )
