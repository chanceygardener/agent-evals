"""kgeval configuration: the single source of truth for env vars.

Langfuse fields accept the un-prefixed ``LANGFUSE_*`` names used by
the Langfuse SDK and compose stacks; neo4j fields fall back to the
``KG_NEO4J_*`` names so a kg-assistant ``.env`` works unchanged when
kgeval evaluates graphs that live in kg-assistant's Neo4j.
"""

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class KgevalConfig(BaseSettings):
    """Typed view over the process environment."""

    model_config = SettingsConfigDict(
        env_prefix='KGEVAL_',
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
    )

    # --- langfuse observability -----------------------------------------
    langfuse_host: str = Field(
        default='http://localhost:3000',
        validation_alias=AliasChoices('LANGFUSE_HOST', 'KGEVAL_LANGFUSE_HOST'),
    )
    langfuse_public_key: str = Field(
        default='',
        validation_alias=AliasChoices(
            'LANGFUSE_PUBLIC_KEY', 'KGEVAL_LANGFUSE_PUBLIC_KEY'
        ),
    )
    langfuse_secret_key: str = Field(
        default='',
        validation_alias=AliasChoices(
            'LANGFUSE_SECRET_KEY', 'KGEVAL_LANGFUSE_SECRET_KEY'
        ),
    )

    # --- graph store (candidate graphs live here) ------------------------
    neo4j_uri: str = Field(
        default='bolt://localhost:7687',
        validation_alias=AliasChoices('KGEVAL_NEO4J_URI', 'KG_NEO4J_URI'),
    )
    neo4j_user: str = Field(
        default='neo4j',
        validation_alias=AliasChoices('KGEVAL_NEO4J_USER', 'KG_NEO4J_USER'),
    )
    neo4j_password: str = Field(
        default='graphiti-local-password',
        validation_alias=AliasChoices(
            'KGEVAL_NEO4J_PASSWORD', 'KG_NEO4J_PASSWORD'
        ),
    )

    # --- canonical re-embedding ------------------------------------------
    encoder_model: str = 'sentence-transformers/all-MiniLM-L6-v2'

    # --- alignment / scoring knobs ----------------------------------------
    tau_node: float = 0.5
    tau_rel: float = 0.5
    tau_band: float = 0.15
    fgw_alpha: float = 0.5
    strict_anchor: bool = True
    smatch_restarts: int = 8


@lru_cache(maxsize=1)
def load_kgeval_config() -> KgevalConfig:
    """Load (and cache) the kgeval configuration from the env."""
    return KgevalConfig()
