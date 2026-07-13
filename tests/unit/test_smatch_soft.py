"""Hill-climbing aligner on graphs with known optimal alignments."""

from alignment_helpers import (
    UNRELATED,
    assert_recovers_story,
    build_candidate,
    build_gold,
)
from kgeval.align.smatch_soft import SmatchSoftAligner
from kgeval.graphmodel.schema import KGNode


def test_recovers_paraphrased_story():
    alignment = SmatchSoftAligner().align(build_candidate(), build_gold())
    assert_recovers_story(alignment)
    assert alignment.aligner_name == 'smatch'


def test_node_order_does_not_change_the_alignment():
    alignment = SmatchSoftAligner().align(
        build_candidate(reverse_node_order=True), build_gold()
    )
    assert_recovers_story(alignment)


def test_seeded_runs_are_deterministic():
    first = SmatchSoftAligner(seed=7).align(build_candidate(), build_gold())
    second = SmatchSoftAligner(seed=7).align(build_candidate(), build_gold())
    assert first == second


def test_unrelated_extra_node_stays_unmapped():
    candidate = build_candidate()
    candidate = candidate.model_copy(
        update={
            'nodes': [
                *candidate.nodes,
                KGNode(id='c4', label='Zeta', embedding=UNRELATED),
            ]
        }
    )
    alignment = SmatchSoftAligner().align(candidate, build_gold())
    assert 'c4' not in alignment.node_mapping
    assert_recovers_story(alignment)
