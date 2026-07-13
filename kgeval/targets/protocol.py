"""The contract between kgeval and the systems it evaluates.

kgeval never imports an evaluated system; systems register a factory
under the ``kgeval.targets`` entry-point group (or are addressed as
``module:factory``) returning an object satisfying whichever
capability protocols it supports. Protocols are structural — targets
need not import this module, though the result models here are the
required return types.
"""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class TargetRunResult(BaseModel):
    """Outcome of one end-to-end run of a target system."""

    output: dict[str, Any]
    trace_id: str | None = None
    retrieved_context: list[str] = Field(default_factory=list)
    latency_ms: int
    extra: dict[str, Any] = Field(default_factory=dict)


class RetrieveResult(BaseModel):
    """Outcome of one retrieval call against a target system."""

    passages: list[str]
    latency_ms: int


class IngestResult(BaseModel):
    """Outcome of ingesting one document into a target system."""

    group_id: str
    detail: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class EvalTarget(Protocol):
    """Minimum surface every target exposes."""

    name: str
    conditions: list[str]


@runtime_checkable
class SupportsRun(Protocol):
    """Target that can run its full task end to end."""

    name: str
    conditions: list[str]

    async def run(
        self, condition: str, payload: dict[str, Any], session_id: str
    ) -> TargetRunResult: ...


@runtime_checkable
class SupportsIngest(Protocol):
    """Target that can ingest documents into its stores."""

    name: str

    async def ingest_document(
        self,
        document_title: str,
        content: str,
        source_uri: str | None = None,
        group_id_override: str | None = None,
    ) -> IngestResult: ...


@runtime_checkable
class SupportsRetrieve(Protocol):
    """Target that can answer retrieval queries in a named mode."""

    name: str

    async def retrieve(self, query: str, mode: str) -> RetrieveResult: ...
