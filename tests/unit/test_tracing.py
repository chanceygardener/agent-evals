"""Tracing must degrade gracefully when unconfigured."""

import logging

from kgeval.config import KgevalConfig
from kgeval.tracing import langfuse_setup
from kgeval.tracing.baml_collector_bridge import (
    new_collector,
    record_baml_generation,
)

LANGFUSE_ENV_VARS = (
    'LANGFUSE_PUBLIC_KEY',
    'LANGFUSE_SECRET_KEY',
    'KGEVAL_LANGFUSE_PUBLIC_KEY',
    'KGEVAL_LANGFUSE_SECRET_KEY',
)


def clear_client_cache():
    langfuse_setup._cached_default_client.cache_clear()


def clear_langfuse_env(monkeypatch):
    for var in LANGFUSE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_missing_keys_disable_tracing_with_warning(caplog, monkeypatch):
    clear_langfuse_env(monkeypatch)
    clear_client_cache()
    with caplog.at_level(logging.WARNING):
        client = langfuse_setup.initialize_langfuse(
            KgevalConfig(_env_file=None)
        )
    assert client is None
    assert any(
        'langfuse tracing disabled' in r.message for r in caplog.records
    )
    clear_client_cache()


def test_traced_span_noops_when_disabled(monkeypatch):
    clear_langfuse_env(monkeypatch)
    clear_client_cache()
    with langfuse_setup.traced_span('turn', session='s1') as span:
        assert span is None
    clear_client_cache()


def test_recording_empty_collector_is_safe(monkeypatch):
    clear_langfuse_env(monkeypatch)
    clear_client_cache()
    collector = new_collector('AnyFunction')
    record_baml_generation(collector)  # must not raise
    clear_client_cache()
