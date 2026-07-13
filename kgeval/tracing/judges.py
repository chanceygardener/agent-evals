"""LLM-as-judge entry points backed by the kgeval BAML client.

These give evaluation jobs a stable contract: judge a (question,
answer, evidence) triple or a (query, passages) pair and attach the
verdict to a trace as Langfuse scores. The BAML client is injectable
so tests can substitute fakes without an LLM endpoint.
"""

import logging
from typing import Any

from kgeval.baml_client import b as _default_judge_client
from kgeval.baml_client.types import (
    GroundednessJudgment,
    RelevanceJudgment,
)

logger = logging.getLogger(__name__)


async def judge_answer_groundedness(
    question: str,
    answer: str,
    evidence: str,
    judge_client: Any = _default_judge_client,
) -> GroundednessJudgment:
    """Score how well an answer is supported by its evidence."""
    return await judge_client.JudgeAnswerGroundedness(
        question=question, answer=answer, evidence=evidence
    )


async def judge_retrieval_relevance(
    query: str,
    retrieved_passages: str,
    judge_client: Any = _default_judge_client,
) -> RelevanceJudgment:
    """Score how relevant retrieved passages were to the query."""
    return await judge_client.JudgeRetrievalRelevance(
        query=query, retrieved_passages=retrieved_passages
    )
