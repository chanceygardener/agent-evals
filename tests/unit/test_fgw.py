"""Fused Gromov-Wasserstein aligner on the same known-optimum graphs."""

from alignment_helpers import (
    assert_recovers_story,
    build_candidate,
    build_gold,
)
from kgeval.align.base import get_aligner
from kgeval.align.fgw import FGWAligner
from kgeval.config import KgevalConfig


def test_recovers_paraphrased_story():
    alignment = FGWAligner().align(build_candidate(), build_gold())
    assert_recovers_story(alignment)
    assert alignment.aligner_name == 'fgw'
    assert 0.0 < alignment.meta['transported_mass'] <= 1.0 + 1e-6


def test_runs_are_deterministic():
    first = FGWAligner().align(build_candidate(), build_gold())
    second = FGWAligner().align(build_candidate(), build_gold())
    assert first == second


def test_alpha_extremes_still_recover_this_easy_story():
    for alpha in (0.05, 0.95):
        alignment = FGWAligner(alpha=alpha).align(
            build_candidate(), build_gold()
        )
        assert alignment.node_mapping['c1'] == 'g_acme'


def test_get_aligner_builds_both_backends_from_config():
    config = KgevalConfig(_env_file=None)
    smatch_alignment = get_aligner('smatch', config).align(
        build_candidate(), build_gold()
    )
    fgw_alignment = get_aligner('fgw', config).align(
        build_candidate(), build_gold()
    )
    # interchangeability: one assertion helper consumes both
    assert_recovers_story(smatch_alignment)
    assert_recovers_story(fgw_alignment)
