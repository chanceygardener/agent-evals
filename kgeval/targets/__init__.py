"""Target-system plugin surface: protocols and plugin loading."""

from kgeval.targets.protocol import (
    EvalTarget,
    IngestResult,
    RetrieveResult,
    SupportsIngest,
    SupportsRetrieve,
    SupportsRun,
    TargetRunResult,
)

__all__ = [
    'EvalTarget',
    'IngestResult',
    'RetrieveResult',
    'SupportsIngest',
    'SupportsRetrieve',
    'SupportsRun',
    'TargetRunResult',
]
