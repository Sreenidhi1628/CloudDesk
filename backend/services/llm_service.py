"""Provider wrapper for the Gemini API (using the official google-genai SDK).

Reads GEMINI_API_KEY and GEMINI_MODEL from backend/.env. Never hardcodes secrets.
"""

import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Callable, Optional

from dotenv import load_dotenv

logger = logging.getLogger("clouddesk.llm")

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

DEFAULT_MODEL = "gemini-helium"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 20000  # 20 seconds per call
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_SECONDS = 1.0

FRIENDLY_BUSY_MESSAGE = "The AI service is temporarily busy. Please try again in a moment."
FRIENDLY_TIMEOUT_MESSAGE = "The AI took too long to respond. Please try again in a moment."


class LLMTimeoutError(TimeoutError):
    """Raised when the Gemini API exceeds the configured timeout."""


class LLMServiceUnavailableError(RuntimeError):
    """Raised when Gemini remains unavailable (503/429) after retries and fallback."""


def _is_retryable_status(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        code in msg
        for code in (
            "503",
            "429",
            "504",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "RATE LIMIT",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
        )
    )


def _is_timeout_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return isinstance(exc, TimeoutError) or any(
        code in msg for code in ("504", "DEADLINE_EXCEEDED", "TIMEOUT")
    )


class LLMService:
    """Thin wrapper around the Gemini API supporting text and JSON responses."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.fallback_model = fallback_model or os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep_fn
        self._client = None

    def _get_client(self):
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Add it to backend/.env before calling Gemini."
            )
        if self._client is None:
            # Lazy-import google-genai so server startup and login stay fast
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=DEFAULT_TIMEOUT_MS),
            )
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        """Send a prompt to Gemini and return the reply text.

        Retries 503/429/timeout errors up to ``max_retries`` times with increasing
        delays, then falls back to ``fallback_model`` (default: gemini-3.5-flash-lite).
        """
        from google.genai import types

        client = self._get_client()
        candidates = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidates.append(self.fallback_model)

        last_err: Optional[Exception] = None
        for model_idx, model_name in enumerate(candidates):
            config_kwargs: dict = {}
            if model_name == "gemini-helium":
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            if system_instruction:
                config_kwargs["system_instruction"] = system_instruction
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"

            # Up to max_retries retries on primary; 1 quick retry on fallback to stay fast
            retries_for_model = self.max_retries if model_idx == 0 else min(1, self.max_retries)
            for attempt in range(retries_for_model + 1):
                t0 = time.perf_counter()
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    logger.info(
                        "gemini_call model=%s attempt=%d ms=%.1f status=ok",
                        model_name,
                        attempt + 1,
                        elapsed_ms,
                    )
                    return (response.text or "").strip()
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    last_err = exc
                    logger.warning(
                        "gemini_call model=%s attempt=%d ms=%.1f status=error err=%s",
                        model_name,
                        attempt + 1,
                        elapsed_ms,
                        type(exc).__name__,
                    )
                    if not _is_retryable_status(exc):
                        raise
                    if attempt < retries_for_model:
                        delay = self.base_delay * (2 ** attempt)
                        logger.info(
                            "gemini_retry model=%s retry=%d/%d delay=%.1fs",
                            model_name,
                            attempt + 1,
                            retries_for_model,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    # Exhausted retries on this model — move to fallback if available
                    if model_idx < len(candidates) - 1:
                        logger.warning(
                            "gemini_fallback from=%s to=%s",
                            model_name,
                            candidates[model_idx + 1],
                        )
                    break

        if last_err is not None:
            if _is_timeout_error(last_err):
                raise LLMTimeoutError(FRIENDLY_TIMEOUT_MESSAGE) from last_err
            if _is_retryable_status(last_err):
                raise LLMServiceUnavailableError(FRIENDLY_BUSY_MESSAGE) from last_err
            raise last_err
        return ""

    def generate_json(self, prompt: str, system_instruction: Optional[str] = None) -> dict:
        """Ask Gemini to respond with JSON and safely parse the result."""
        json_instruction = (
            "Respond with a single valid JSON object only. "
            "Do not include markdown code fences or extra commentary outside the JSON."
        )
        combined_system = (
            f"{system_instruction}\n\n{json_instruction}"
            if system_instruction
            else json_instruction
        )
        raw = self.generate_text(prompt, system_instruction=combined_system, json_mode=True)
        return _parse_json_object(raw)


def _parse_json_object(raw: str) -> dict:
    """Extract and parse a JSON object from an LLM response string."""
    cleaned = raw.strip()
    # Strip optional ```json ... ``` fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try extracting the outermost {...} block as a fallback
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not parse JSON from LLM output: {raw[:200]}")


llm_service = LLMService()
