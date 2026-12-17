"""AI-Native Teams — gateway + task-aware routing for Week 10.

Two LLM tasks of different difficulty go through one choke point (`generate`). The easy
task is routed to a small local model, the hard task to a stronger/code-specialised model,
and any primary failure falls back once to a safe default — never in a loop.

Models are configured at the top; override them from the environment to swap providers
without touching the code (LiteLLM model ids, e.g. ``gpt-4o-mini`` or ``ollama/llama3.1:8b``).

Setup:
    pip install -r requirements.txt
    python gateway_app.py          # smoke test: one call per task
    python measure.py              # 10 inputs per task -> results.md
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import litellm

# --- model configuration ------------------------------------------------------------
# Local by default: no API key needed, easy task's cost is $0. Swap HARD_MODEL for a hosted
# model id (e.g. "gpt-4o-mini") and set its key in the environment for the hosted setup.
EASY_MODEL = os.environ.get("EASY_MODEL", "ollama/llama3.1:8b")
HARD_MODEL = os.environ.get("HARD_MODEL", "ollama/qwen2.5-coder:7b")
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "ollama/llama3.1:8b")

REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "120"))

# The router only ever falls back one level; this makes that explicit.
_FALLBACK_DEPTH = 1


@dataclass
class CallResult:
    """What one routed call produced, including the numbers the policy needs."""

    task: str
    requested_model: str
    model_used: str
    text: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    fallback_used: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _pricing_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Cost in USD using LiteLLM's price table; local models resolve to $0."""
    try:
        return float(
            litellm.completion_cost(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )
    except Exception:  # noqa: BLE001 - unknown local model: cost is simply 0
        return 0.0


def _raw_completion(model: str, prompt: str) -> dict:
    resp = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        timeout=REQUEST_TIMEOUT,
    )
    usage = resp.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "text": resp["choices"][0]["message"]["content"].strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": _pricing_cost(model, prompt_tokens, completion_tokens),
    }


def generate(task: str, model: str, prompt: str) -> CallResult:
    """Call ``model``; on any failure call ``FALLBACK_MODEL`` exactly once.

    A failed fallback raises instead of trying again, so a down provider cannot turn into
    an infinite loop. The result records which model actually answered.
    """
    started = time.perf_counter()
    try:
        out = _raw_completion(model, prompt)
        used, fallback = model, False
    except Exception as exc:  # noqa: BLE001 - any provider failure means "try the fallback"
        if _FALLBACK_DEPTH < 1 or model == FALLBACK_MODEL:
            raise RuntimeError(f"model {model} failed: {exc}") from exc
        try:
            out = _raw_completion(FALLBACK_MODEL, prompt)
        except Exception as fallback_exc:  # noqa: BLE001
            raise RuntimeError(
                f"primary {model} failed ({exc}); fallback {FALLBACK_MODEL} failed ({fallback_exc})"
            ) from fallback_exc
        used, fallback = FALLBACK_MODEL, True

    return CallResult(
        task=task,
        requested_model=model,
        model_used=used,
        text=out["text"],
        latency_s=time.perf_counter() - started,
        prompt_tokens=out["prompt_tokens"],
        completion_tokens=out["completion_tokens"],
        cost_usd=out["cost_usd"],
        fallback_used=fallback,
    )


def call_model(model: str, prompt: str) -> str:
    """Single choke point for all model calls — route, log, and fall back here."""
    return generate("custom", model, prompt).text


def route(task: str, prompt: str) -> CallResult:
    """Pick the cheap model for ``easy`` and the strong model for ``hard``."""
    if task == "easy":
        model = EASY_MODEL
    elif task == "hard":
        model = HARD_MODEL
    else:
        raise ValueError(f"unknown task {task!r}; expected 'easy' or 'hard'")
    return generate(task, model, prompt)


# --- The two tasks -----------------------------------------------------------------
SENTIMENT_PROMPT = "Reply with one word (positive/negative/neutral): {review}"
BUG_PROMPT = "Explain the bug in this code and suggest a fix:\n{code}"


def classify_sentiment(review: str) -> str:  # EASY
    return route("easy", SENTIMENT_PROMPT.format(review=review)).text


def explain_bug(code: str) -> str:  # HARD
    return route("hard", BUG_PROMPT.format(code=code)).text


if __name__ == "__main__":
    for label, call in (
        ("easy", lambda: route("easy", SENTIMENT_PROMPT.format(review="This product totally changed my morning routine!"))),
        ("hard", lambda: route("hard", BUG_PROMPT.format(code="def avg(xs): return sum(xs) / len(xs)  # crashes on []"))),
    ):
        result = call()
        print(
            f"[{label}] requested={result.requested_model} used={result.model_used} "
            f"latency={result.latency_s:.2f}s tokens={result.prompt_tokens}+{result.completion_tokens} "
            f"cost=${result.cost_usd:.6f} fallback={result.fallback_used}"
        )
        print(f"  -> {result.text[:300]}")
