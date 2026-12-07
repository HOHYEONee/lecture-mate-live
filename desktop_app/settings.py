"""Save the OpenAI credential in this installation's local configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import set_key

from context_qa.llm import openai_api_key_error


PROJECT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def save_openai_api_key(key: str, path: Path | None = None) -> None:
    key = key.strip()
    if error := openai_api_key_error(key):
        raise ValueError(str(error))
    saved, _, _ = set_key(path or PROJECT_ENV_FILE, "OPENAI_API_KEY", key, quote_mode="always")
    if not saved:
        raise OSError("이 설치 폴더의 .env에 API 키를 저장할 수 없습니다.")
    os.environ["OPENAI_API_KEY"] = key
