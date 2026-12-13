"""Single OpenAI wrapper with environment configuration, content caching, and usage logs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
ENV_PATH = REPO_ROOT / ".env"
if not ENV_PATH.is_file():
    ENV_PATH = CODE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_MODEL = "gemini-2.0-flash"
CALL_DELAY_SECONDS = 1.0
CACHE_DIR = CODE_DIR / ".cache" / "llm"
LOG_PATH = CODE_DIR / "logs" / "llm_calls.jsonl"
_LOCK = threading.Lock()
_CLIENT_LOCK = threading.Lock()
_REQUEST_LOCK = threading.Lock()
_KEY_LOCKS_LOCK = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}
_CLIENT: Any | None = None
_RUN_ID = "unassigned"
_LAST_REQUEST_AT = 0.0
_NO_LLM = threading.Event()


class LLMRateLimitExceeded(RuntimeError):
    """Raised after the configured retries are exhausted on HTTP 429."""


class LLMDisabledError(RuntimeError):
    """Raised when an in-flight plan tries to call the model after fallback."""


def set_run_id(run_id: str) -> None:
    global _RUN_ID
    _RUN_ID = run_id


def set_no_llm(disabled: bool) -> None:
    if disabled:
        _NO_LLM.set()
    else:
        _NO_LLM.clear()


def is_no_llm() -> bool:
    return _NO_LLM.is_set()


def _cache_lock(key: str) -> threading.Lock:
    with _KEY_LOCKS_LOCK:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def _read_config(require_api_key: bool = True) -> tuple[str | None, str, str]:
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("MODEL_NAME") or DEFAULT_MODEL
    vision_model = os.getenv("VLM_MODEL_NAME") or DEFAULT_MODEL
    if require_api_key and (
        not api_key or api_key in {"your_key_here", "replace_with_your_gemini_api_key"}
    ):
        raise RuntimeError("Missing required environment variable OPENAI_API_KEY; set it in .env.")
    return api_key, model, vision_model


def validate_environment(allow_stub: bool = False) -> None:
    """Fail clearly before a live run if provider configuration is incomplete."""
    _read_config(require_api_key=not allow_stub)


def _image_digest(paths: list[Path]) -> list[tuple[str, str]]:
    result = []
    for path in paths:
        content = path.read_bytes()
        result.append((path.name, hashlib.sha256(content).hexdigest()))
    return result


def _model_options(model: str) -> dict[str, str]:
    model_name = model.removeprefix("models/")
    return {"reasoning_effort": "low"} if model_name.startswith("gemini-3") else {}


def _cache_key(
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_paths: list[Path],
    max_tokens: int,
) -> str:
    material = {
        "model": model,
        "reasoning_effort": _model_options(model).get("reasoning_effort"),
        "system": system_prompt,
        "user": user_prompt,
        "images": _image_digest(image_paths),
        "max_tokens": max_tokens,
        "base_url": os.getenv("OPENAI_BASE_URL"),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def _append_log(entry: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n")


def _client() -> Any:
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                api_key, _, _ = _read_config()
                if api_key is None:
                    raise RuntimeError("Missing required environment variable OPENAI_API_KEY; set it in .env.")
                try:
                    from openai import OpenAI
                except ImportError as error:
                    raise RuntimeError("OpenAI dependency is missing; install code/requirements.txt.") from error
                _CLIENT = OpenAI(
                    api_key=os.getenv("OPENAI_API_KEY"),
                    base_url=os.getenv("OPENAI_BASE_URL"),
                )
    return _CLIENT


def _wait_for_request_slot() -> None:
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        elapsed = time.monotonic() - _LAST_REQUEST_AT
        if elapsed < CALL_DELAY_SECONDS:
            time.sleep(CALL_DELAY_SECONDS - elapsed)
        _LAST_REQUEST_AT = time.monotonic()


def _rate_limit_delay(error: Exception, attempt: int) -> float:
    backoff = float(2**attempt)
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    retry_after = headers.get("retry-after") if headers else None
    try:
        retry_after_seconds = float(retry_after)
    except (TypeError, ValueError):
        return random.uniform(backoff * 0.75, backoff * 1.25)
    minimum = max(backoff, retry_after_seconds)
    return minimum + random.uniform(0, min(1.0, minimum * 0.25))


def _content(user_prompt: str, image_paths: list[Path]) -> str | list[dict[str, Any]]:
    if not image_paths:
        return user_prompt
    parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for path in image_paths:
        media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}})
    return parts


def complete(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    vision: bool = False,
    image_paths: list[Path] | None = None,
    max_tokens: int = 1200,
    retries: int = 5,
) -> str:
    """Call the configured model, returning cached text and logging token/latency metadata."""
    if is_no_llm():
        raise LLMDisabledError("LLM calls are disabled for this run.")
    _, planner_model, vision_model = _read_config()
    selected_model = model or (vision_model if vision else planner_model)
    images = image_paths or []
    key = _cache_key(selected_model, system_prompt, user_prompt, images, max_tokens)
    with _cache_lock(key):
        return _complete_cached(
            selected_model, system_prompt, user_prompt, images, max_tokens, retries, key
        )


def _complete_cached(
    selected_model: str,
    system_prompt: str,
    user_prompt: str,
    images: list[Path],
    max_tokens: int,
    retries: int,
    key: str,
) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{key}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        _append_log(
            {
                "provider": "google-gemini",
                "model": selected_model,
                "run_id": _RUN_ID,
                "cache_key": key,
                "cached": True,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": 0,
            }
        )
        return cached["text"]

    client = _client()
    from openai import APIError, RateLimitError

    start = time.perf_counter()
    last_error: APIError | None = None
    attempts = 0
    if retries < 1:
        raise ValueError("retries must be at least 1")
    for attempt in range(retries):
        try:
            _wait_for_request_slot()
            attempts += 1
            response = client.chat.completions.create(
                model=selected_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": _content(user_prompt, images)},
                ],
                temperature=0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                **_model_options(selected_model),
            )
            choice = response.choices[0]
            text = choice.message.content
            if not text:
                raise RuntimeError("The model returned an empty response.")
            usage = response.usage
            finish_reason = choice.finish_reason
            entry = {
                "provider": "google-gemini",
                "model": selected_model,
                "run_id": _RUN_ID,
                "cache_key": key,
                "cached": False,
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "retry_count": attempt,
                "finish_reason": finish_reason,
            }
            descriptor, temporary = tempfile.mkstemp(dir=CACHE_DIR, prefix=".cache-", suffix=".tmp")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                    json.dump({"text": text, "finish_reason": finish_reason}, file, ensure_ascii=False)
                os.replace(temporary, cache_path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            _append_log(entry)
            return text
        except RateLimitError as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(_rate_limit_delay(error, attempt))
        except APIError as error:
            last_error = error
            break
    _append_log(
        {
            "provider": "google-gemini",
            "model": selected_model,
            "run_id": _RUN_ID,
            "cache_key": key,
            "cached": False,
            "status": "error",
            "error_type": type(last_error).__name__ if last_error else "UnknownError",
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "retry_count": max(attempts - 1, 0),
        }
    )
    error_type = type(last_error).__name__ if last_error else "UnknownError"
    status_code = getattr(last_error, "status_code", None)
    if status_code == 429:
        set_no_llm(True)
        raise LLMRateLimitExceeded("Gemini rate limit reached after configured retries.") from None
    if status_code in {401, 403}:
        message = "API credentials rejected; check OPENAI_API_KEY."
    elif status_code == 429:
        message = "Gemini rate limit reached after retries."
    elif status_code == 404:
        message = "Model not found; check MODEL_NAME and VLM_MODEL_NAME."
    else:
        message = "Model request failed."
    raise RuntimeError(f"{message} ({error_type}).") from None


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else stripped


def complete_json(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    vision: bool = False,
    image_paths: list[Path] | None = None,
    max_tokens: int = 1200,
) -> dict[str, Any]:
    arguments = {
        "model": model,
        "vision": vision,
        "image_paths": image_paths,
    }
    text = complete(system_prompt, user_prompt, max_tokens=max_tokens, **arguments)
    try:
        parsed = json.loads(_strip_json_fences(text))
    except json.JSONDecodeError:
        retry_prompt = (
            f"{user_prompt}\n\nYour previous response was incomplete or invalid JSON. "
            "Return one complete, concise JSON object only; preserve the required fields and use [] "
            "for empty arrays."
        )
        text = complete(
            system_prompt,
            retry_prompt,
            max_tokens=max_tokens + 500,
            **arguments,
        )
        try:
            parsed = json.loads(_strip_json_fences(text))
        except json.JSONDecodeError as error:
            raise ValueError(f"Model response is not valid JSON after one retry: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object.")
    return parsed
