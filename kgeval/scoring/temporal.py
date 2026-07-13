"""Bi-temporal consistency scoring (v2 stub).

Graphiti edges are bi-temporal (``valid_at`` / ``invalid_at`` for
world time). Likely extraction failure surfaces this scorer will
target, given matched edge pairs from an Alignment:

- window overlap: per matched pair with gold validity bounds, the
  Jaccard overlap of [valid_at, invalid_at) intervals (candidate
  missing a bound the gold has counts as zero overlap for that side);
- duplicate-fact invalidation: candidate edges asserting a fact the
  gold marks invalidated inside the candidate's claimed window are
  penalized — the classic 'stale fact not invalidated' Graphiti slip.

Both aggregate to [0, 1] and will be logged under
``intrinsic/temporal/*``.
"""

from pydantic import BaseModel

from kgeval.align.base import Alignment
from kgeval.graphmodel.schema import KGraph


class TemporalScores(BaseModel):
    """Aggregate bi-temporal consistency metrics (both in [0, 1])."""

    window_overlap: float
    duplicate_invalidation_rate: float


def score_temporal_consistency(
    alignment: Alignment, candidate: KGraph, gold: KGraph
) -> TemporalScores:
    """Not implemented in v1; see module docstring for the design."""
    raise NotImplementedError(
        'temporal consistency scoring is a v2 feature; '
        'see kgeval.scoring.temporal module docstring'
    )
