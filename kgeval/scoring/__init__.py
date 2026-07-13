"""Aligner-agnostic scoring of solved graph correspondences."""

from kgeval.scoring.decomposed import (
    GraphComparisonScores,
    score_alignment,
)

__all__ = ['GraphComparisonScores', 'score_alignment']
