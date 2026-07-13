"""run_comparison orchestration over injected fakes."""

from pathlib import Path

import kgeval.experiments.compare as compare_module
from alignment_helpers import (
    ACME,
    ACME_SYNONYM,
    ACQUIRED,
    ACQUIRED_SYNONYM,
    BETA,
    BETA_SYNONYM,
    GAMMA,
    GAMMA_SYNONYM,
    SUPPLIES,
    SUPPLIES_SYNONYM,
    build_candidate,
)
from kgeval.config import KgevalConfig
from kgeval.experiments.compare import run_comparison
from kgeval.graphmodel.schema import KGraph

GOLD_YAML = """
graph_id: gold__story
nodes:
  - {id: g_acme, label: Acme}
  - {id: g_beta, label: Beta}
  - {id: g_gamma, label: Gamma}
edges:
  - {source: g_acme, target: g_beta, relation: acquired}
  - {source: g_beta, target: g_gamma, relation: supplies}
"""

VECTORS = {
    'Acme': ACME,
    'Acme Inc': ACME_SYNONYM,
    'Beta': BETA,
    'Beta Corp': BETA_SYNONYM,
    'Gamma': GAMMA,
    'Gamma LLC': GAMMA_SYNONYM,
    'acquired': ACQUIRED,
    'purchased': ACQUIRED_SYNONYM,
    'supplies': SUPPLIES,
    'ships to': SUPPLIES_SYNONYM,
}


class LookupEncoder:
    """Deterministic label -> vector table; no model download."""

    def embed_graph(self, graph: KGraph) -> KGraph:
        return KGraph(
            graph_id=graph.graph_id,
            nodes=[
                node.model_copy(update={'embedding': VECTORS[node.label]})
                for node in graph.nodes
            ],
            edges=[
                edge.model_copy(
                    update={'embedding': VECTORS[edge.relation_label]}
                )
                for edge in graph.edges
            ],
        )


async def test_compare_pipeline_end_to_end(tmp_path, monkeypatch):
    gold_path = tmp_path / 'gold.yaml'
    gold_path.write_text(GOLD_YAML, encoding='utf-8')
    recorded: list[dict] = []
    monkeypatch.setattr(
        compare_module,
        'record_metric_score',
        lambda name, value, **kwargs: recorded.append(
            {'name': name, 'value': value, **kwargs}
        ),
    )

    async def load_candidate(group_id: str) -> KGraph:
        assert group_id == 'group-under-test'
        return build_candidate()

    report = await run_comparison(
        'group-under-test',
        Path(gold_path),
        'smatch',
        config=KgevalConfig(_env_file=None),
        load_candidate=load_candidate,
        encoder=LookupEncoder(),
        experiment_run_id='run-42',
    )
    assert report.gold_graph_id == 'gold__story'
    assert report.scores.entity.f1 > 0.9
    assert report.scores.triple.f1 > 0.85
    assert report.alignment.node_mapping['c1'] == 'g_acme'

    names = {entry['name'] for entry in recorded}
    assert 'intrinsic/entity_f1' in names
    assert 'intrinsic/triple_recall' in names
    assert len(recorded) == 9
    assert all(entry['experiment_run_id'] == 'run-42' for entry in recorded)
    assert all(entry['metadata']['aligner'] == 'smatch' for entry in recorded)


async def test_adjudicator_is_threaded_through(tmp_path, monkeypatch):
    gold_path = tmp_path / 'gold.yaml'
    gold_path.write_text(GOLD_YAML, encoding='utf-8')
    monkeypatch.setattr(
        compare_module,
        'record_metric_score',
        lambda *args, **kwargs: None,
    )
    judged: list[str] = []

    async def judge(candidate_triple: str, gold_triple: str) -> bool:
        judged.append(candidate_triple)
        return True

    async def load_candidate(group_id: str) -> KGraph:
        return build_candidate()

    # Wide borderline band: every matched pair goes to the judge.
    config = KgevalConfig(_env_file=None).model_copy(
        update={'tau_rel': 0.5, 'tau_band': 0.5}
    )
    report = await run_comparison(
        'group-under-test',
        Path(gold_path),
        'smatch',
        config=config,
        load_candidate=load_candidate,
        encoder=LookupEncoder(),
        adjudicate_fn=judge,
    )
    assert judged  # borderline pairs actually reached the judge
    assert report.alignment.meta['adjudicated_pairs'] == len(judged)
    assert all(score == 1.0 for score in report.alignment.edge_pair_scores)
