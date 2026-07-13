"""Join intrinsic and extrinsic scores from one experiment run.

The research question: does graph fidelity (intrinsic) predict
downstream task performance (extrinsic)? Scores are joined on
``metadata.pair_key`` — intrinsic scores default it to the candidate
group_id, dataset items declare which graph they exercise — and each
(intrinsic metric, extrinsic metric per condition) pair with enough
joined observations gets Pearson and Spearman coefficients.

Rank ties in the Spearman computation are broken by order rather
than averaged (crude but dependency-free); treat near-tie data with
appropriate suspicion.
"""

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from kgeval.datasets.langfuse_datasets import require_langfuse_client
from kgeval.tracing.scores import EXTRINSIC_PREFIX, INTRINSIC_PREFIX

logger = logging.getLogger(__name__)

_MIN_PAIRED_OBSERVATIONS = 3

# (run_id) -> score dicts {name, value, metadata}
ScoreFetcher = Callable[[str], list[dict[str, Any]]]


class CorrelationRow(BaseModel):
    """One intrinsic-vs-extrinsic correlation."""

    intrinsic_metric: str
    extrinsic_metric: str
    pearson: float
    spearman: float
    observations: int


class RunReport(BaseModel):
    """Summary of one experiment run's scores."""

    experiment_run_id: str
    intrinsic_means: dict[str, float] = Field(default_factory=dict)
    extrinsic_means: dict[str, float] = Field(default_factory=dict)
    correlations: list[CorrelationRow] = Field(default_factory=list)


def _default_score_fetcher(run_id: str) -> list[dict[str, Any]]:
    """Page through the Langfuse score API, filter by run id.

    The public score API has no metadata filter, so pages are
    filtered client-side on metadata.experiment_run_id.
    """
    client = require_langfuse_client()
    scores: list[dict[str, Any]] = []
    page = 1
    while True:
        response = client.api.score_v_2.get(page=page, limit=100)
        for score in response.data:
            metadata = getattr(score, 'metadata', None) or {}
            if metadata.get('experiment_run_id') == run_id:
                scores.append(
                    {
                        'name': score.name,
                        'value': score.value,
                        'metadata': metadata,
                    }
                )
        if page >= response.meta.total_pages:
            break
        page += 1
    return scores


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(float)


def _series_key(score: dict[str, Any]) -> str:
    """Extrinsic scores split into one series per condition."""
    condition = (score.get('metadata') or {}).get('condition')
    return f'{score["name"]}[{condition}]' if condition else score['name']


def _pair_key(score: dict[str, Any]) -> str | None:
    metadata = score.get('metadata') or {}
    return metadata.get('pair_key') or metadata.get('candidate_group_id')


def build_run_report(
    experiment_run_id: str,
    score_fetcher: ScoreFetcher | None = None,
) -> RunReport:
    """Means for every metric plus paired correlations."""
    fetcher = score_fetcher or _default_score_fetcher
    scores = fetcher(experiment_run_id)
    intrinsic = [s for s in scores if s['name'].startswith(INTRINSIC_PREFIX)]
    extrinsic = [s for s in scores if s['name'].startswith(EXTRINSIC_PREFIX)]

    # series name -> pair_key -> value (later observations win)
    def collect(
        entries: list[dict[str, Any]],
    ) -> dict[str, dict[str, float]]:
        series: dict[str, dict[str, float]] = {}
        for entry in entries:
            key = _pair_key(entry)
            if key is None:
                continue
            series.setdefault(_series_key(entry), {})[key] = float(
                entry['value']
            )
        return series

    intrinsic_series = collect(intrinsic)
    extrinsic_series = collect(extrinsic)

    correlations: list[CorrelationRow] = []
    for intrinsic_name, intrinsic_values in intrinsic_series.items():
        for extrinsic_name, extrinsic_values in extrinsic_series.items():
            shared = sorted(intrinsic_values.keys() & extrinsic_values.keys())
            if len(shared) < _MIN_PAIRED_OBSERVATIONS:
                continue
            x = np.array([intrinsic_values[k] for k in shared])
            y = np.array([extrinsic_values[k] for k in shared])
            correlations.append(
                CorrelationRow(
                    intrinsic_metric=intrinsic_name,
                    extrinsic_metric=extrinsic_name,
                    pearson=_pearson(x, y),
                    spearman=_pearson(_ranks(x), _ranks(y)),
                    observations=len(shared),
                )
            )

    def means(entries: list[dict[str, Any]]) -> dict[str, float]:
        by_name: dict[str, list[float]] = {}
        for entry in entries:
            by_name.setdefault(_series_key(entry), []).append(
                float(entry['value'])
            )
        return {
            name: float(np.mean(values))
            for name, values in sorted(by_name.items())
        }

    return RunReport(
        experiment_run_id=experiment_run_id,
        intrinsic_means=means(intrinsic),
        extrinsic_means=means(extrinsic),
        correlations=correlations,
    )
