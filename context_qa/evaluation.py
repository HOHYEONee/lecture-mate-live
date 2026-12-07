"""Evaluation telemetry shared by the Full and Recent-window strategies."""

from dataclasses import asdict

from .llm import FakeLLM, OpenAIClient, Usage


PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
PRICING_DATE = "2026-12-06"
STANDARD_PRICING = {
    "models": ("gpt-6.1-sol", "gpt-6.2-sol"),
    "response_service_tier": "default",
    "normal_input_usd_per_million": 2,
    "cache_read_usd_per_million": .1,
    "cache_write_usd_per_million": 2.5,
    "cache_write_12h_usd_per_million": 5,
    "output_usd_per_million": 10,
    "long_context_input_tokens": 272_000,
    "long_context_input_multiplier": 2,
    "long_context_output_multiplier": 1.5,
}


def model_settings(llm) -> dict:
    if llm is None:
        return {"provider": "OpenAI", **OpenAIClient.configured_settings()}
    return {
        "provider": type(llm).__name__,
        "model": getattr(llm, "model", type(llm).__name__),
        **{key: getattr(llm, key, None) for key in
           ("reasoning_effort", "image_detail", "max_output_tokens", "timeout_s")},
    }


def capture_attempt(llm, stream, error_code: str | None) -> dict:
    usage = getattr(stream, "usage", None)
    fake = isinstance(llm, FakeLLM)
    model = getattr(stream, "response_model", None)
    tier = getattr(stream, "service_tier", None)
    cost = None
    if usage is not None and getattr(llm, "public_openai_endpoint", False):
        cost = _standard_cost(model, tier, usage)
    return {
        "response_id": getattr(stream, "response_id", None),
        "response_model": model,
        "service_tier": tier,
        "usage": asdict(usage) if usage is not None and not fake else None,
        "api_cost_usd": cost,
        "error_code": error_code,
        "api_attempt": not fake,
    }


def _standard_cost(model: str | None, tier: str | None, usage: Usage) -> float | None:
    rates = STANDARD_PRICING
    if model not in rates["models"] or tier != rates["response_service_tier"]:
        return None
    cached, written = usage.cached_input_tokens, usage.cache_write_tokens
    counts = (cached, written, usage.input_tokens, usage.output_tokens)
    if any(type(value) is not int or value < 0 for value in counts) or cached + written > usage.input_tokens:
        return None
    # CLUE submits no cache TTL options. OpenAI's unmodified default is 30m.
    long_write = usage.cache_write_12h_tokens or 0
    if not 0 <= long_write <= written:
        return None
    normal = usage.input_tokens - cached - written
    long_context = usage.input_tokens > rates["long_context_input_tokens"]
    input_rate = rates["long_context_input_multiplier"] if long_context else 1
    output_rate = rates["long_context_output_multiplier"] if long_context else 1
    return round((
        input_rate * (normal * rates["normal_input_usd_per_million"] + cached * rates["cache_read_usd_per_million"]
                      + (written - long_write) * rates["cache_write_usd_per_million"]
                      + long_write * rates["cache_write_12h_usd_per_million"])
        + output_rate * usage.output_tokens * rates["output_usd_per_million"]
    ) / 1_000_000, 10)


def total_usage(attempts: list[dict], key: str) -> int | None:
    if attempts and all(a["usage"] is not None and a["usage"][key] is not None for a in attempts):
        return sum(a["usage"][key] for a in attempts)
    return None


def total_cost(attempts: list[dict]) -> float | None:
    if attempts and all(a["api_cost_usd"] is not None for a in attempts):
        return round(sum(a["api_cost_usd"] for a in attempts), 10)
    return None
