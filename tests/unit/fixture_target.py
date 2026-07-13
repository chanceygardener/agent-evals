"""A minimal dotted-path-loadable target used by loading tests."""

from kgeval.targets.protocol import IngestResult, RetrieveResult


class FixtureTarget:
    name = 'fixture-target'
    conditions = ['only-mode']

    def __init__(self):
        self.ingest_calls: list[dict] = []

    async def ingest_document(
        self,
        document_title: str,
        content: str,
        source_uri: str | None = None,
        group_id_override: str | None = None,
    ) -> IngestResult:
        self.ingest_calls.append(
            {
                'document_title': document_title,
                'content': content,
                'source_uri': source_uri,
                'group_id_override': group_id_override,
            }
        )
        return IngestResult(
            group_id=group_id_override or 'fixture-group',
            detail={'calls': len(self.ingest_calls)},
        )

    async def retrieve(self, query: str, mode: str) -> RetrieveResult:
        return RetrieveResult(
            passages=[f'[{mode}] result for {query}'], latency_ms=1
        )


def build_target() -> FixtureTarget:
    return FixtureTarget()
