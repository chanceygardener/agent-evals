"""Push and fetch benchmark datasets in Langfuse.

The Langfuse client is injectable everywhere; the default is the
process-wide client, and a clear error is raised when Langfuse is
unconfigured (datasets, unlike tracing, cannot degrade to a no-op).
"""

import logging
from typing import Any

from kgeval.datasets.definitions import DatasetDefinition
from kgeval.tracing import initialize_langfuse

logger = logging.getLogger(__name__)


def require_langfuse_client(client: Any = None) -> Any:
    """The provided client, or the configured default (or raise)."""
    resolved = client or initialize_langfuse()
    if resolved is None:
        raise RuntimeError(
            'this operation needs Langfuse: set LANGFUSE_PUBLIC_KEY '
            'and LANGFUSE_SECRET_KEY (see agent-evals/.env.example)'
        )
    return resolved


def push_dataset(definition: DatasetDefinition, client: Any = None) -> None:
    """Create/refresh a Langfuse dataset from a definition."""
    resolved = require_langfuse_client(client)
    resolved.create_dataset(
        name=definition.name, description=definition.description
    )
    for item in definition.items:
        resolved.create_dataset_item(
            dataset_name=definition.name,
            id=item.item_id,
            input=item.input,
            expected_output=item.expected_output,
            metadata=item.metadata,
        )
    logger.info(
        'pushed dataset %r (%d items) to langfuse',
        definition.name,
        len(definition.items),
    )


def fetch_dataset(name: str, client: Any = None) -> Any:
    """The Langfuse dataset object (items carry .run linkage)."""
    return require_langfuse_client(client).get_dataset(name)
