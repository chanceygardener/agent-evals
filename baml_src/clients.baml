// LLM client definitions.
//
// The judge endpoint is env-configured so evaluation can point at any
// OpenAI-compatible server (local MLX/vLLM or hosted) without code
// changes.

retry_policy JudgeEndpointRetry {
  max_retries 3
  strategy {
    type exponential_backoff
    delay_ms 500
    multiplier 2.0
    max_delay_ms 8000
  }
}

client<llm> JudgeModel {
  provider openai-generic
  retry_policy JudgeEndpointRetry
  options {
    base_url env.KGEVAL_JUDGE_BASE_URL
    model env.KGEVAL_JUDGE_MODEL
    api_key env.KGEVAL_JUDGE_API_KEY
  }
}
