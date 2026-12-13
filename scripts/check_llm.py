"""Verify the configured model endpoint without exposing credentials."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
ENV_PATH = REPO_ROOT / ".env"
if not ENV_PATH.is_file():
    ENV_PATH = CODE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)


def main() -> int:
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key in {"your_key_here", "replace_with_your_gemini_api_key"}:
            raise RuntimeError("Missing API key")
        model = os.getenv("MODEL_NAME") or "gemini-2.0-flash"
        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "say ok"}],
            max_tokens=5,
        )
    except Exception as error:
        print(type(error).__name__)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
