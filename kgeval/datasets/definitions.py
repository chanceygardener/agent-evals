"""Dataset authoring format (YAML) for extrinsic benchmarks.

Items are target-agnostic: ``input`` is whatever payload the target
system's ``run`` accepts (for kgrisk, a RiskAnalysisInput dump) and
``expected_output`` whatever the extrinsic scorer compares against.
``metadata.pair_key`` links an item to the intrinsic scores of a
candidate graph (usually its group_id) so the report command can
correlate the two families.
"""

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class DatasetItem(BaseModel):
    """One benchmark case."""

    item_id: str
    input: dict[str, Any]
    expected_output: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetDefinition(BaseModel):
    """A named benchmark: pushable to Langfuse as a dataset."""

    name: str
    description: str | None = None
    items: list[DatasetItem]

    @model_validator(mode='after')
    def _unique_item_ids(self) -> 'DatasetDefinition':
        item_ids = [item.item_id for item in self.items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError(f'dataset {self.name!r}: duplicate item_ids')
        return self


def load_dataset_definition(path: Path) -> DatasetDefinition:
    """Parse and validate one dataset YAML file."""
    definition = DatasetDefinition.model_validate(
        yaml.safe_load(path.read_text(encoding='utf-8'))
    )
    logger.info(
        'loaded dataset %r from %s: %d items',
        definition.name,
        path,
        len(definition.items),
    )
    return definition
