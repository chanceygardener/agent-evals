// LLM-as-judge functions. Groundedness/relevance moved here from
// kg-assistant so evaluation datasets accumulate against a stable
// contract owned by kgeval; triple equivalence adjudicates
// borderline-similarity matches during graph comparison.

class GroundednessJudgment {
  score int @description("1 (fabricated) to 5 (fully grounded)")
  justification string
  unsupported_claims string[] @description(#"
    Claims in the answer not supported by the evidence
  "#)
}

function JudgeAnswerGroundedness(
  question: string,
  answer: string,
  evidence: string
) -> GroundednessJudgment {
  client JudgeModel
  prompt #"
    {{ _.role("system") }}
    You are a strict evaluator. Judge whether the answer is
    grounded in the evidence. Do not reward fluency; reward
    faithfulness.

    {{ ctx.output_format }}

    {{ _.role("user") }}
    Question: {{ question }}

    Answer: {{ answer }}

    Evidence: {{ evidence }}
  "#
}

class RelevanceJudgment {
  score int @description("1 (irrelevant) to 5 (directly on point)")
  justification string
}

function JudgeRetrievalRelevance(
  query: string,
  retrieved_passages: string
) -> RelevanceJudgment {
  client JudgeModel
  prompt #"
    {{ _.role("system") }}
    Judge how relevant the retrieved passages are to the query.

    {{ ctx.output_format }}

    {{ _.role("user") }}
    Query: {{ query }}

    Passages: {{ retrieved_passages }}
  "#
}

class TripleAdjudication {
  equivalent bool @description(#"
    True only when the two triples assert the same fact about the
    same entities, allowing paraphrase but not changes in meaning,
    direction, or participants
  "#)
  justification string
}

function JudgeTripleEquivalence(
  candidate_triple: string,
  gold_triple: string
) -> TripleAdjudication {
  client JudgeModel
  prompt #"
    {{ _.role("system") }}
    You adjudicate whether two knowledge-graph triples express the
    same fact. Paraphrases and synonyms are equivalent; reversed
    direction, different participants, negation, or a materially
    different relation are not.

    {{ ctx.output_format }}

    {{ _.role("user") }}
    Candidate triple: {{ candidate_triple }}

    Gold triple: {{ gold_triple }}
  "#
}
