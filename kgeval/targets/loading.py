"""Resolve evaluated systems without importing them statically.

Two spec forms, tried in order:

1. an entry-point name in the ``kgeval.targets`` group (systems
   register a factory in their pyproject; the kgeval CLI runs inside
   the system's venv so the plugin is importable);
2. a ``module:factory`` dotted path for ad-hoc targets.
"""

import importlib
import logging
from importlib.metadata import entry_points

from kgeval.targets.protocol import EvalTarget

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = 'kgeval.targets'


def installed_target_names() -> list[str]:
    """Entry-point names registered in this environment."""
    return sorted(
        entry_point.name
        for entry_point in entry_points(group=ENTRY_POINT_GROUP)
    )


def resolve_target(spec: str) -> EvalTarget:
    """Load and build the target a spec refers to."""
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        if entry_point.name == spec:
            logger.info('resolving target %r via entry point', spec)
            factory = entry_point.load()
            return factory()
    if ':' in spec:
        module_name, _, factory_name = spec.partition(':')
        logger.info('resolving target %r via dotted path', spec)
        module = importlib.import_module(module_name)
        factory = getattr(module, factory_name)
        return factory()
    installed = installed_target_names()
    raise LookupError(
        f'no target named {spec!r}; installed entry points: '
        f'{installed or "(none)"} — or pass a module:factory path'
    )
