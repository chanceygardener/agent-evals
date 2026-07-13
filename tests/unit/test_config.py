"""Env alias behavior: unprefixed langfuse vars, KG_NEO4J_* fallback."""

from kgeval.config import KgevalConfig


def _fresh_config(monkeypatch, env: dict[str, str]) -> KgevalConfig:
    for var in (
        'LANGFUSE_HOST',
        'KGEVAL_LANGFUSE_HOST',
        'KGEVAL_NEO4J_URI',
        'KG_NEO4J_URI',
    ):
        monkeypatch.delenv(var, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return KgevalConfig(_env_file=None)


def test_unprefixed_langfuse_host_is_read(monkeypatch):
    config = _fresh_config(
        monkeypatch, {'LANGFUSE_HOST': 'http://elsewhere:3000'}
    )
    assert config.langfuse_host == 'http://elsewhere:3000'


def test_neo4j_falls_back_to_kg_prefix(monkeypatch):
    config = _fresh_config(
        monkeypatch, {'KG_NEO4J_URI': 'bolt://kg-host:7687'}
    )
    assert config.neo4j_uri == 'bolt://kg-host:7687'


def test_kgeval_neo4j_prefix_wins_over_kg_prefix(monkeypatch):
    config = _fresh_config(
        monkeypatch,
        {
            'KG_NEO4J_URI': 'bolt://kg-host:7687',
            'KGEVAL_NEO4J_URI': 'bolt://eval-host:7687',
        },
    )
    assert config.neo4j_uri == 'bolt://eval-host:7687'


def test_defaults_target_local_stack(monkeypatch):
    config = _fresh_config(monkeypatch, {})
    assert config.langfuse_host == 'http://localhost:3000'
    assert config.neo4j_uri == 'bolt://localhost:7687'
    assert 0.0 < config.tau_node <= 1.0
