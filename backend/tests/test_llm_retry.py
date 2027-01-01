"""Tests for Gemini 503/429 retry backoff, fallback model, and friendly errors."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.llm_service import (
    FRIENDLY_BUSY_MESSAGE,
    LLMService,
    LLMServiceUnavailableError,
    LLMTimeoutError,
)


class _Resp:
    def __init__(self, text: str):
        self.text = text


def test_retries_503_up_to_3_times_with_increasing_delays_then_succeeds(monkeypatch):
    calls: list[str] = []
    sleeps: list[float] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(model)
            if len(calls) <= 3:
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return _Resp("Recovered answer")

    class FakeClient:
        models = FakeModels()

    svc = LLMService(
        api_key="dummy-key",
        model="gemini-helium",
        fallback_model="gemini-3.5-flash-lite",
        max_retries=3,
        base_delay=1.0,
        sleep_fn=lambda d: sleeps.append(d),
    )
    monkeypatch.setattr(svc, "_get_client", lambda: FakeClient())

    out = svc.generate_text("test prompt")
    assert out == "Recovered answer"
    assert calls == ["gemini-helium"] * 4  # initial + 3 retries
    assert sleeps == [1.0, 2.0, 4.0]  # strictly increasing delays


def test_falls_back_to_secondary_model_after_429_exhaustion(monkeypatch):
    calls: list[str] = []
    sleeps: list[float] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(model)
            if model == "gemini-helium":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
            return _Resp("Fallback answer")

    class FakeClient:
        models = FakeModels()

    svc = LLMService(
        api_key="dummy-key",
        model="gemini-helium",
        fallback_model="gemini-3.5-flash-lite",
        max_retries=3,
        base_delay=1.0,
        sleep_fn=lambda d: sleeps.append(d),
    )
    monkeypatch.setattr(svc, "_get_client", lambda: FakeClient())

    out = svc.generate_text("test prompt")
    assert out == "Fallback answer"
    assert calls == ["gemini-helium"] * 4 + ["gemini-3.5-flash-lite"]
    assert sleeps == [1.0, 2.0, 4.0]


def test_both_models_503_raises_friendly_message_never_raw_error(monkeypatch):
    class FakeModels:
        def generate_content(self, model, contents, config):
            raise RuntimeError("503 UNAVAILABLE: {'error': {'message': 'raw secret details'}}")

    class FakeClient:
        models = FakeModels()

    svc = LLMService(
        api_key="dummy-key",
        model="gemini-helium",
        fallback_model="gemini-3.5-flash-lite",
        max_retries=3,
        base_delay=0.1,
        sleep_fn=lambda _d: None,
    )
    monkeypatch.setattr(svc, "_get_client", lambda: FakeClient())

    with pytest.raises(LLMServiceUnavailableError) as exc_info:
        svc.generate_text("test prompt")
    assert str(exc_info.value) == FRIENDLY_BUSY_MESSAGE
    assert "503" not in str(exc_info.value)
    assert "raw secret" not in str(exc_info.value)


def test_timeout_raises_friendly_timeout_message(monkeypatch):
    class FakeModels:
        def generate_content(self, model, contents, config):
            raise TimeoutError("504 DEADLINE_EXCEEDED")

    class FakeClient:
        models = FakeModels()

    svc = LLMService(
        api_key="dummy-key",
        model="gemini-helium",
        fallback_model="gemini-3.5-flash-lite",
        max_retries=1,
        base_delay=0.1,
        sleep_fn=lambda _d: None,
    )
    monkeypatch.setattr(svc, "_get_client", lambda: FakeClient())

    with pytest.raises(LLMTimeoutError, match="took too long to respond"):
        svc.generate_text("test prompt")
