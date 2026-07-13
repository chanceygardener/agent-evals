"""Langfuse client lifecycle and tracing helpers.

Tracing degrades gracefully: when the API keys are not configured the
module logs one WARNING and every helper becomes a no-op, so the
instrumented system runs identically with or without observability.
"""

import logging
from contextlib import contextmanager, nullcontext
from functools import lru_cache

from langfuse import Langfuse

from kgeval.config import KgevalConfig, load_kgeval_config

logger = logging.getLogger(__name__)


def _build_client(config: KgevalConfig) -> Langfuse | None:
    if not (config.langfuse_public_key and config.langfuse_secret_key):
        logger.warning(
            'langfuse tracing disabled: LANGFUSE_PUBLIC_KEY / '
            'LANGFUSE_SECRET_KEY not configured'
        )
        return None
    logger.info('langfuse tracing enabled -> %s', config.langfuse_host)
    return Langfuse(
        public_key=config.langfuse_public_key,
        secret_key=config.langfuse_secret_key,
        host=config.langfuse_host,
    )


@lru_cache(maxsize=1)
def _cached_default_client() -> Langfuse | None:
    return _build_client(load_kgeval_config())


def initialize_langfuse(
    config: KgevalConfig | None = None,
) -> Langfuse | None:
    """Create the process-wide Langfuse client, or None if
    unconfigured. Passing an explicit config bypasses the cache
    (used by tests)."""
    if config is not None:
        return _build_client(config)
    return _cached_default_client()


@contextmanager
def traced_span(name: str, **attributes):
    """Span context manager that no-ops when tracing is disabled."""
    client = initialize_langfuse()
    if client is None:
        with nullcontext():
            yield None
        return
    with client.start_as_current_observation(
        as_type='span', name=name, input=attributes or None
    ) as span:
        yield span


def flush_traces() -> None:
    """Flush buffered events (call on shutdown)."""
    client = initialize_langfuse()
    if client is not None:
        client.flush()
