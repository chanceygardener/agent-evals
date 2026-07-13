"""Correlation math over synthetic score sets."""

import pytest

from kgeval.experiments.report import build_run_report


def score(name, value, pair_key, condition=None):
    metadata = {'experiment_run_id': 'r', 'pair_key': pair_key}
    if condition:
        metadata['condition'] = condition
    return {'name': name, 'value': value, 'metadata': metadata}


def test_perfectly_correlated_metrics():
    scores = []
    for key, intrinsic_value in (('a', 0.2), ('b', 0.5), ('c', 0.9)):
        scores.append(score('intrinsic/triple_f1', intrinsic_value, key))
        scores.append(
            score(
                'extrinsic/finding_recall',
                intrinsic_value / 2,
                key,
                condition='kg_grounded',
            )
        )
    report = build_run_report('r', score_fetcher=lambda run_id: scores)
    assert report.intrinsic_means['intrinsic/triple_f1'] == (
        pytest.approx((0.2 + 0.5 + 0.9) / 3)
    )
    row = report.correlations[0]
    assert row.intrinsic_metric == 'intrinsic/triple_f1'
    assert row.extrinsic_metric == ('extrinsic/finding_recall[kg_grounded]')
    assert row.pearson == pytest.approx(1.0)
    assert row.spearman == pytest.approx(1.0)
    assert row.observations == 3


def test_anticorrelated_metrics():
    scores = []
    for key, x, y in (('a', 0.1, 0.9), ('b', 0.5, 0.5), ('c', 0.9, 0.1)):
        scores.append(score('intrinsic/entity_f1', x, key))
        scores.append(score('extrinsic/latency_ms', y, key, condition='c1'))
    report = build_run_report('r', score_fetcher=lambda run_id: scores)
    assert report.correlations[0].pearson == pytest.approx(-1.0)
    assert report.correlations[0].spearman == pytest.approx(-1.0)


def test_too_few_pairs_yields_no_correlation():
    scores = [
        score('intrinsic/entity_f1', 0.5, 'a'),
        score('extrinsic/finding_f1', 0.5, 'a', condition='c1'),
    ]
    report = build_run_report('r', score_fetcher=lambda run_id: scores)
    assert report.correlations == []
    assert report.extrinsic_means == {'extrinsic/finding_f1[c1]': 0.5}


def test_conditions_become_separate_series():
    scores = []
    for key, value in (('a', 0.2), ('b', 0.5), ('c', 0.9)):
        scores.append(score('intrinsic/triple_f1', value, key))
        scores.append(
            score('extrinsic/finding_f1', value, key, condition='kg')
        )
        scores.append(score('extrinsic/finding_f1', 0.5, key, condition='vec'))
    report = build_run_report('r', score_fetcher=lambda run_id: scores)
    by_extrinsic = {row.extrinsic_metric: row for row in report.correlations}
    assert by_extrinsic['extrinsic/finding_f1[kg]'].pearson == pytest.approx(
        1.0
    )
    # constant series: correlation degenerates to 0 by convention
    assert by_extrinsic['extrinsic/finding_f1[vec]'].pearson == pytest.approx(
        0.0
    )
