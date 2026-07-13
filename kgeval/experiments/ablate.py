"""Extrinsic ablation: every dataset item through every condition.

Runs a SupportsRun target over a Langfuse dataset once per condition,
scores each run against the item's expected output, and logs scores
under the extrinsic/ namespace with the item's ``pair_key`` so the
report command can join them against intrinsic graph-fidelity scores.
"""

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from kgeval.datasets.langfuse_datasets import fetch_dataset
from kgeval.targets.protocol import SupportsRun
from kgeval.tracing import extrinsic_score_name, record_metric_score

logger = logging.getLogger(__name__)

DatasetProvider = Callable[[str], Any]


class ConditionResult(BaseModel):
    """All extrinsic metrics for one condition."""

    condition: str
    item_scores: dict[str, dict[str, float]]
    mean_scores: dict[str, float] = Field(default_factory=dict)


class AblationReport(BaseModel):
    """Side-by-side outcome of one ablation run."""

    dataset_name: str
    experiment_run_id: str
    conditions: list[ConditionResult]
    deltas: dict[str, float] = Field(default_factory=dict)


def finding_overlap_scores(
    expected_output: dict[str, Any], output: dict[str, Any]
) -> dict[str, float]:
    """Compare predicted vs expected findings.

    Set overlap on triggered guideline_refs gives precision/recall/F1;
    overall_severity match (when the expectation declares one) gives a
    0/1 accuracy.
    """
    expected_refs = {
        ref
        for finding in expected_output.get('findings', [])
        for ref in finding.get('guideline_refs', [])
    }
    predicted_refs = {
        ref
        for finding in output.get('findings', [])
        for ref in finding.get('guideline_refs', [])
    }
    overlap = len(expected_refs & predicted_refs)
    precision = (
        overlap / len(predicted_refs)
        if predicted_refs
        else float(not expected_refs)
    )
    recall = (
        overlap / len(expected_refs)
        if expected_refs
        else float(not predicted_refs)
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    scores = {
        'finding_precision': precision,
        'finding_recall': recall,
        'finding_f1': f1,
    }
    expected_severity = expected_output.get('overall_severity')
    if expected_severity is not None:
        scores['severity_accuracy'] = float(
            output.get('overall_severity') == expected_severity
        )
    return scores


async def run_ablation(
    target: SupportsRun,
    dataset_name: str,
    conditions: list[str],
    experiment_run_id: str,
    dataset_provider: DatasetProvider | None = None,
) -> AblationReport:
    """Benchmark every condition over every dataset item."""
    provider = dataset_provider or fetch_dataset
    dataset = provider(dataset_name)
    condition_results: list[ConditionResult] = []
    for condition in conditions:
        item_scores: dict[str, dict[str, float]] = {}
        for item in dataset.items:
            run_name = f'{experiment_run_id}:{condition}'
            with item.run(run_name=run_name) as root_span:
                result = await target.run(
                    condition,
                    item.input,
                    session_id=f'{run_name}:{item.id}',
                )
                metrics = finding_overlap_scores(
                    item.expected_output or {}, result.output
                )
                metrics['latency_ms'] = float(result.latency_ms)
                pair_key = (item.metadata or {}).get('pair_key', item.id)
                trace_id = getattr(root_span, 'trace_id', None)
                for name, value in metrics.items():
                    record_metric_score(
                        extrinsic_score_name(name),
                        value,
                        trace_id=trace_id or result.trace_id,
                        metadata={
                            'condition': condition,
                            'pair_key': pair_key,
                            'dataset': dataset_name,
                            'item_id': item.id,
                        },
                        experiment_run_id=experiment_run_id,
                    )
            item_scores[item.id] = metrics
        condition_results.append(
            ConditionResult(
                condition=condition,
                item_scores=item_scores,
                mean_scores=_mean_scores(item_scores),
            )
        )
        logger.info(
            'condition %r: %s',
            condition,
            condition_results[-1].mean_scores,
        )
    return AblationReport(
        dataset_name=dataset_name,
        experiment_run_id=experiment_run_id,
        conditions=condition_results,
        deltas=_deltas(condition_results),
    )


def _mean_scores(
    item_scores: dict[str, dict[str, float]],
) -> dict[str, float]:
    if not item_scores:
        return {}
    names = next(iter(item_scores.values())).keys()
    return {
        name: float(np.mean([scores[name] for scores in item_scores.values()]))
        for name in names
    }


def _deltas(results: list[ConditionResult]) -> dict[str, float]:
    """First condition minus second, per metric (ablation delta)."""
    if len(results) != 2:
        return {}
    first, second = results
    return {
        name: first.mean_scores[name] - second.mean_scores[name]
        for name in first.mean_scores
        if name in second.mean_scores
    }
