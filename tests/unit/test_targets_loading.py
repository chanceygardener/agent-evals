"""Target resolution: entry points first, dotted paths as fallback."""

import pytest

import kgeval.targets.loading as loading
from fixture_target import FixtureTarget, build_target
from kgeval.targets.protocol import (
    EvalTarget,
    SupportsIngest,
    SupportsRetrieve,
)


class FakeEntryPoint:
    name = 'registered-target'

    @staticmethod
    def load():
        return build_target


def test_dotted_path_resolution():
    target = loading.resolve_target('fixture_target:build_target')
    assert isinstance(target, FixtureTarget)
    assert isinstance(target, EvalTarget)


def test_entry_point_resolution_wins_over_dotted_path(monkeypatch):
    monkeypatch.setattr(
        loading, 'entry_points', lambda group: [FakeEntryPoint()]
    )
    target = loading.resolve_target('registered-target')
    assert isinstance(target, FixtureTarget)
    assert loading.installed_target_names() == ['registered-target']


def test_unknown_spec_lists_installed_targets(monkeypatch):
    monkeypatch.setattr(loading, 'entry_points', lambda group: [])
    with pytest.raises(LookupError, match='no target named'):
        loading.resolve_target('nonexistent')


def test_fixture_target_satisfies_capability_protocols():
    target = build_target()
    assert isinstance(target, SupportsIngest)
    assert isinstance(target, SupportsRetrieve)
