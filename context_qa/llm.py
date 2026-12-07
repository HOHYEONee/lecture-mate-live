from __future__ import annotations

import base64
import os
import threading
import time
from email.utils import parsedate_to_datetime
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Iterator, Protocol, TypeAlias

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_TIMEOUT_S = 60
IMAGE_DETAILS = ("auto", "low", "high")

_MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    path: Path


ContentPart: TypeAlias = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class LLMRequest:
    instructions: str
    parts: tuple[ContentPart, ...]


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    cache_write_12h_tokens: int | None = None
    reasoning_tokens: int | None = None


class LLMError(Exception):
    def __init__(self, code: str, message: str, transient: bool = False,
                 retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.transient = transient
        self.retry_after_s = retry_after_s


def retry_after_seconds(exc: BaseException) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", {})
    try:
        if milliseconds := headers.get("retry-after-ms"):
            seconds = float(milliseconds) / 1000
            return max(0., seconds) if isfinite(seconds) else None
        if value := headers.get("retry-after"):
            try:
                seconds = float(value)
                return max(0., seconds) if isfinite(seconds) else None
            except ValueError:
                return max(0., parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return None


TRANSIENT_ERROR_NAMES = frozenset(
    {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "ConnectionError", "TimeoutError"}
)


def is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    return any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__)


def env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def env_choice(name: str, choices: tuple[str, ...], default: str) -> str:
    raw = os.environ.get(name, "").strip().lower()
    return raw if raw in choices else default


def openai_api_key_error(key: str) -> LLMError | None:
    key = key.strip()
    if not key:
        return LLMError("llm_api_key_required", "CLUE의 API 키 설정에서 OpenAI 키를 입력하세요.")
    if not key.isascii() or not key.isprintable() or any(character.isspace() for character in key):
        return LLMError("llm_api_key_invalid", "OpenAI API 키 형식이 올바르지 않습니다. 발급된 키를 다시 입력하세요.")
    return None


def _openai_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if error := openai_api_key_error(key):
        raise error
    return key


class LLMStream(Protocol):
    usage: Usage | None

    def __iter__(self) -> Iterator[str]: ...

    def close(self) -> None: ...


class LLMClient(Protocol):
    def stream(self, request: LLMRequest) -> LLMStream: ...


class _GeneratorStream:
    def __init__(self) -> None:
        self.usage: Usage | None = None
        self.response_id: str | None = None
        self.response_model: str | None = None
        self.service_tier: str | None = None
        self._gen: Iterator[str] | None = None

    def _bind(self, gen: Iterator[str]) -> _GeneratorStream:
        self._gen = gen
        return self

    def __iter__(self) -> Iterator[str]:
        assert self._gen is not None
        return self._gen

    def close(self) -> None:
        close = getattr(self._gen, "close", None)
        if close is not None:
            close()


class FakeLLM:
    def __init__(
        self,
        text: str = "화면과 전사를 근거로 한 테스트 답변입니다.",
        chunk_size: int = 4,
        delay_s: float = 0.0,
        error: Exception | None = None,
        fail_after_chunks: int = 0,
        hold: threading.Event | None = None,
    ) -> None:
        self.text = text
        self.chunk_size = chunk_size
        self.delay_s = delay_s
        self.error = error
        self.fail_after_chunks = fail_after_chunks
        self.hold = hold
        self.model = "fake-llm"
        self.requests: list[LLMRequest] = []

    def stream(self, request: LLMRequest) -> LLMStream:
        self.requests.append(request)
        stream = _GeneratorStream()
        return stream._bind(self._generate(stream))

    def _generate(self, stream: _GeneratorStream) -> Iterator[str]:
        chunks = [self.text[i : i + self.chunk_size] for i in range(0, len(self.text), self.chunk_size)]
        for n, chunk in enumerate(chunks):
            if self.error is not None and n == self.fail_after_chunks:
                raise self.error
            if n == 1 and self.hold is not None:
                self.hold.wait(timeout=5)
            if self.delay_s:
                time.sleep(self.delay_s)
            yield chunk
        if self.error is not None and self.fail_after_chunks >= len(chunks):
            raise self.error
        stream.usage = Usage(input_tokens=len(self.requests[-1].parts), output_tokens=len(chunks))


class OpenAIClient:
    @staticmethod
    def configured_settings() -> dict:
        detail = os.environ.get("CLUE_IMAGE_DETAIL") or "auto"
        return {
            "model": os.environ.get("CLUE_MODEL") or DEFAULT_MODEL,
            "reasoning_effort": os.environ.get("CLUE_REASONING_EFFORT") or None,
            "image_detail": detail if detail in IMAGE_DETAILS else "auto",
            "max_output_tokens": env_int("CLUE_MAX_OUTPUT_TOKENS", None),
            "timeout_s": env_int("CLUE_TIMEOUT_S", DEFAULT_TIMEOUT_S),
        }

    def __init__(
        self,
        model: str | None = None,
        reasoning_effort: str | None = None,
        image_detail: str | None = None,
        max_output_tokens: int | None = None,
        client: Any | None = None,
        timeout_s: float | None = None,
    ) -> None:
        settings = self.configured_settings()
        self.model = model or settings["model"]
        self.reasoning_effort = reasoning_effort or settings["reasoning_effort"]
        detail = image_detail or settings["image_detail"]
        self.image_detail = detail if detail in IMAGE_DETAILS else "auto"
        self.max_output_tokens = max_output_tokens or settings["max_output_tokens"]
        self.timeout_s = timeout_s or settings["timeout_s"]
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise LLMError("llm_unavailable", "openai package is not installed") from exc
            _openai_api_key()
            try:
                client = OpenAI(api_key=_openai_api_key, timeout=self.timeout_s, max_retries=0)
            except Exception as exc:
                raise LLMError("llm_unavailable", "OpenAI 클라이언트를 초기화하지 못했습니다.") from None
        self._client = client
        base_url = getattr(client, "base_url", None)
        self.public_openai_endpoint = getattr(base_url, "host", None) == "api.openai.com"

    def build_input(self, request: LLMRequest) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for part in request.parts:
            if isinstance(part, TextPart):
                content.append({"type": "input_text", "text": part.text})
            else:
                content.append(
                    {"type": "input_image", "image_url": _data_url(part.path), "detail": self.image_detail}
                )
        return [{"role": "user", "content": content}]

    def stream(self, request: LLMRequest) -> LLMStream:
        return self.stream_timed(request)

    def stream_timed(self, request: LLMRequest, on_request=None) -> LLMStream:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": request.instructions,
            "input": self.build_input(request),
            "stream": True,
            "truncation": "disabled",
            "service_tier": "auto",
        }
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.max_output_tokens:
            kwargs["max_output_tokens"] = self.max_output_tokens
        try:
            if on_request is not None:
                on_request()
            events = self._client.responses.create(**kwargs)
        except LLMError:
            raise
        except Exception as exc:
            if failure := _openai_access_error(exc):
                raise failure from None
            if _context_limit(exc):
                raise LLMError("llm_context_limit", "입력이 모델의 맥락 한도를 초과했습니다.") from None
            if type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}:
                raise LLMError("llm_request_failed", "OpenAI에 연결하지 못했습니다. 인터넷 연결을 확인하세요.", True) from exc
            raise LLMError("llm_request_failed", f"OpenAI 요청을 완료하지 못했습니다 ({type(exc).__name__}).",
                           is_transient(exc), retry_after_seconds(exc)) from None
        stream = _GeneratorStream()
        return stream._bind(self._read(events, stream, evaluation_retry=on_request is not None))

    def _read(self, events: Any, stream: _GeneratorStream, *, evaluation_retry: bool = False) -> Iterator[str]:
        completed = False
        try:
            for event in events:
                kind = getattr(event, "type", "")
                response = getattr(event, "response", None)
                if response is not None:
                    stream.response_id = getattr(response, "id", None) or stream.response_id
                    stream.response_model = getattr(response, "model", None) or stream.response_model
                    stream.service_tier = getattr(response, "service_tier", None) or stream.service_tier
                    usage = getattr(response, "usage", None)
                    if usage is not None:
                        details = getattr(usage, "input_tokens_details", None)
                        writes = getattr(details, "cache_write_tokens_details", None)
                        stream.usage = Usage(
                            usage.input_tokens, usage.output_tokens,
                            getattr(details, "cached_tokens", None),
                            getattr(details, "cache_write_tokens", None),
                            getattr(writes, "ttl_12h_tokens", None),
                            getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None),
                        )
                if kind == "response.output_text.delta":
                    yield event.delta
                elif kind == "response.completed":
                    completed = True
                elif kind == "response.failed":
                    error = getattr(event.response, "error", None)
                    if failure := _openai_access_error(error):
                        raise failure
                    code = "llm_context_limit" if _context_limit(error) else "llm_response_failed"
                    raise LLMError(code, "OpenAI 응답 생성에 실패했습니다.",
                                   evaluation_retry and getattr(error, "code", None) in {
                                       "server_error", "rate_limit_exceeded",
                                   })
                elif kind == "response.incomplete":
                    details = getattr(event.response, "incomplete_details", None)
                    reason = str(getattr(details, "reason", "incomplete"))
                    code = "llm_context_limit" if reason in _CONTEXT_CODES else "llm_incomplete"
                    raise LLMError(code, reason)
                elif kind == "error":
                    if failure := _openai_access_error(event):
                        raise failure
                    code = "llm_context_limit" if _context_limit(event) else "llm_stream_error"
                    raise LLMError(code, "OpenAI 응답 스트림에 오류가 발생했습니다.")
            if not completed:
                raise LLMError("llm_stream_error", "OpenAI stream ended before response.completed", True)
        except LLMError:
            raise
        except Exception as exc:
            if failure := _openai_access_error(exc):
                raise failure from None
            raise LLMError("llm_stream_error", f"OpenAI 응답을 완료하지 못했습니다 ({type(exc).__name__}).",
                           is_transient(exc), retry_after_seconds(exc)) from None
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()


def _openai_access_error(error: Any) -> LLMError | None:
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if status == 401 or code == "invalid_api_key":
        return LLMError("llm_auth_failed", "OpenAI 인증에 실패했습니다. API 키를 확인하거나 다시 입력하세요.")
    if status == 403 or code == "insufficient_permissions":
        return LLMError("llm_permission_denied", "이 키에 요청 권한이 없습니다. OpenAI 프로젝트와 모델 사용 권한을 확인하세요.")
    return None


_CONTEXT_CODES = {"context_length_exceeded", "context_window_exceeded", "input_too_long"}


def _context_limit(error: Any) -> bool:
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    code = getattr(error, "code", None)
    if isinstance(body, dict):
        code = code or body.get("code")
    message = str(getattr(error, "message", None) or error).lower()
    return code in _CONTEXT_CODES or "maximum context length" in message or "exceeds the context window" in message


def _data_url(path: Path) -> str:
    mime = _MIME_TYPES.get(path.suffix.lower())
    if mime is None:
        raise LLMError("unsupported_image", f"unsupported image type: {path.name}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"
