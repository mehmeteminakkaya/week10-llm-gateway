"""Unit tests for the gateway: routing, fallback, and loop safety (no network).

`_raw_completion` is the only function that touches LiteLLM, so tests replace it with a
dict shaped like its real return value and assert on routing/fallback decisions.
"""

import pytest

import gateway_app as gw


def _raw(text="ok", cost=0.001):
    return {"text": text, "prompt_tokens": 12, "completion_tokens": 3, "cost_usd": cost}


@pytest.fixture
def cheap_models(monkeypatch):
    monkeypatch.setattr(gw, "EASY_MODEL", "cheap-model")
    monkeypatch.setattr(gw, "HARD_MODEL", "strong-model")
    monkeypatch.setattr(gw, "FALLBACK_MODEL", "fallback-model")


def test_route_sends_easy_to_easy_model(monkeypatch, cheap_models):
    calls = []

    def fake(model, prompt):
        calls.append(model)
        return _raw("positive")

    monkeypatch.setattr(gw, "_raw_completion", fake)
    result = gw.route("easy", "hi")
    assert result.requested_model == "cheap-model"
    assert result.model_used == "cheap-model"
    assert result.text == "positive"
    assert calls == ["cheap-model"]


def test_route_sends_hard_to_hard_model(monkeypatch, cheap_models):
    seen = []
    monkeypatch.setattr(gw, "_raw_completion", lambda m, p: (seen.append(m), _raw())[1])
    gw.route("hard", "hi")
    assert seen == ["strong-model"]


def test_unknown_task_is_rejected(cheap_models):
    with pytest.raises(ValueError):
        gw.route("medium", "hi")


def test_primary_failure_falls_back_once(monkeypatch, cheap_models):
    calls = []

    def fake(model, prompt):
        calls.append(model)
        if model == "strong-model":
            raise RuntimeError("provider down")
        return _raw("fallback answer")

    monkeypatch.setattr(gw, "_raw_completion", fake)
    result = gw.route("hard", "hi")
    assert result.model_used == "fallback-model"
    assert result.fallback_used is True
    assert result.text == "fallback answer"
    assert calls == ["strong-model", "fallback-model"]


def test_fallback_failure_raises_and_does_not_loop(monkeypatch, cheap_models):
    calls = []

    def fake(model, prompt):
        calls.append(model)
        raise RuntimeError("everything down")

    monkeypatch.setattr(gw, "_raw_completion", fake)
    with pytest.raises(RuntimeError):
        gw.route("hard", "hi")
    assert calls == ["strong-model", "fallback-model"]  # exactly one fallback attempt


def test_primary_equal_to_fallback_does_not_retry(monkeypatch, cheap_models):
    monkeypatch.setattr(gw, "FALLBACK_MODEL", "strong-model")
    calls = []

    def fake(model, prompt):
        calls.append(model)
        raise RuntimeError("down")

    monkeypatch.setattr(gw, "_raw_completion", fake)
    with pytest.raises(RuntimeError):
        gw.route("hard", "hi")
    assert calls == ["strong-model"]


def test_cost_and_tokens_are_reported(monkeypatch, cheap_models):
    monkeypatch.setattr(gw, "_raw_completion", lambda m, p: _raw(cost=0.002))
    result = gw.route("easy", "hi")
    assert result.cost_usd == pytest.approx(0.002)
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 3


def test_call_model_returns_text(monkeypatch, cheap_models):
    monkeypatch.setattr(gw, "_raw_completion", lambda m, p: _raw("hello"))
    assert gw.call_model("cheap-model", "hi") == "hello"


def test_raw_completion_reads_litellm_response(monkeypatch):
    """The real wrapper: choices + usage -> our dict, with price from LiteLLM."""

    def fake_completion(**kwargs):
        return {
            "choices": [{"message": {"content": "  hi  "}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    monkeypatch.setattr(gw.litellm, "completion", fake_completion)
    monkeypatch.setattr(gw, "_pricing_cost", lambda *a, **k: 0.5)
    out = gw._raw_completion("some-model", "hello")
    assert out == {
        "text": "hi",
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "cost_usd": 0.5,
    }
