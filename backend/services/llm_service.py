"""Provider wrapper for the Gemini API (using the official google-genai SDK).

Reads GEMINI_API_KEY and GEMINI_MODEL from backend/.env. Never hardcodes secrets.
"""

import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger("clouddesk.llm")

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

DEFAULT_MODEL = "gemini-helium"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 20000  # 20 seconds per call


class LLMTimeoutError(TimeoutError):
    """Raised when the Gemini API exceeds the configured timeout."""


class LLMService:
    """Thin wrapper around the Gemini API supporting text and JSON responses."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.fallback_model = fallback_model or os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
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

        Falls back once to gemini-3.5-flash-lite on temporary 503/504/429 errors.
        """
        from google.genai import types

        client = self._get_client()
        candidates = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidates.append(self.fallback_model)

        last_err: Optional[Exception] = None
        for model_name in candidates:
            config_kwargs: dict = {}
            if model_name == "gemini-helium":
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            if system_instruction:
                config_kwargs["system_instruction"] = system_instruction
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"

            t0 = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                logger.info("gemini_call model=%s ms=%.1f status=ok", model_name, elapsed_ms)
                return (response.text or "").strip()
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                msg = str(exc)
                last_err = exc
                logger.warning("gemini_call model=%s ms=%.1f status=error err=%s", model_name, elapsed_ms, type(exc).__name__)
                if any(code in msg for code in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "429", "Timeout", "timeout")):
                    continue
                raise

        if last_err is not None:
            msg = str(last_err)
            if any(code in msg for code in ("504", "DEADLINE_EXCEEDED", "Timeout", "timeout")) or isinstance(last_err, TimeoutError):
                raise LLMTimeoutError(
                    "The AI took too long to respond. Please try again in a moment."
                ) from last_err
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
