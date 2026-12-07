"""Evaluation telemetry shared by the Full and Recent-window strategies."""

from dataclasses import asdict

from .llm import FakeLLM, OpenAIClient, Usage


PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
PRICING_DATE = "2026-12-06"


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
    if model not in {"gpt-6.1-sol", "gpt-6.2-sol"} or tier != "default":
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
    input_rate, output_rate = (2, 1.5) if usage.input_tokens > 272_000 else (1, 1)
    return round((
        input_rate * (normal * 2 + cached * .1 + (written - long_write) * 2.5 + long_write * 5)
        + output_rate * usage.output_tokens * 10
    ) / 1_000_000, 10)


def total_usage(attempts: list[dict], key: str) -> int | None:
    if attempts and all(a["usage"] is not None and a["usage"][key] is not None for a in attempts):
        return sum(a["usage"][key] for a in attempts)
    return None


def total_cost(attempts: list[dict]) -> float | None:
    if attempts and all(a["api_cost_usd"] is not None for a in attempts):
        return round(sum(a["api_cost_usd"] for a in attempts), 10)
    return None
