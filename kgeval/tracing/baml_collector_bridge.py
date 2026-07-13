"""Bridge BAML Collector logs into Langfuse generation observations.

Every BAML call in an instrumented system passes a ``Collector``;
afterwards this bridge converts the captured request/response/usage
into a Langfuse generation so prompts, completions, and token counts
appear inside the current trace.
"""

import logging

from baml_py import Collector

from kgeval.tracing.langfuse_setup import initialize_langfuse

logger = logging.getLogger(__name__)


def new_collector(function_name: str) -> Collector:
    """A fresh collector for one BAML call."""
    return Collector(name=function_name)


def record_baml_generation(collector: Collector) -> None:
    """Publish the collector's last call as a Langfuse generation.

    Defensive by design: observability must never break the host
    system, so failures are logged and swallowed.
    """
    client = initialize_langfuse()
    if client is None:
        return
    log = collector.last
    if log is None:
        return
    try:
        usage = getattr(log, 'usage', None)
        usage_details = {}
        if usage is not None:
            input_tokens = getattr(usage, 'input_tokens', None)
            output_tokens = getattr(usage, 'output_tokens', None)
            if input_tokens is not None:
                usage_details['input'] = input_tokens
            if output_tokens is not None:
                usage_details['output'] = output_tokens
        with client.start_as_current_observation(
            as_type='generation',
            name=getattr(log, 'function_name', 'baml-call'),
            input=str(getattr(log, 'raw_llm_request', ''))[:8000] or None,
            output=str(getattr(log, 'raw_llm_response', ''))[:8000] or None,
        ) as generation:
            if usage_details:
                generation.update(usage_details=usage_details)
    except Exception:
        logger.exception('failed to record BAML generation in langfuse')
