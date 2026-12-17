# Week 10 writeup — Gateway, routing and cost

Two LLM tasks of different difficulty go through one LiteLLM choke point. This writeup
records the routing/fallback configuration, the measured latency and token numbers from 10
inputs per task, the routing policy, and what I learned.

## 1. Routing and fallback configuration

All model ids are environment-overridable (`EASY_MODEL`, `HARD_MODEL`, `FALLBACK_MODEL`);
**no keys are committed** — hosted providers read their key from the environment.

| Role | Model used here | Why this choice |
| --- | --- | --- |
| `EASY_MODEL` | `ollama/llama3.1:8b` | sentiment is a one-word classification; the small local model answers in ~0.09s warm and costs $0 |
| `HARD_MODEL` | `ollama/qwen2.5-coder:7b` | bug explanations are code reasoning; a code-specialised model is the stronger choice |
| `FALLBACK_MODEL` | `ollama/llama3.1:8b` | safe default if the primary errors or times out |

**Rules (in `gateway_app.py`):**

- `route(task, prompt)` sends `easy` → `EASY_MODEL`, `hard` → `HARD_MODEL`, anything else is
  an error. There is no silent default for unknown tasks.
- `generate(task, model, prompt)` is the single choke point: if the primary raises
  (HTTP error, timeout after `REQUEST_TIMEOUT`, bad response), it calls `FALLBACK_MODEL`
  **exactly once**. If the fallback also fails, it raises — and if the primary *is* the
  fallback model, it raises without retrying. The fallback depth is a constant, so a down
  provider cannot create a loop.
- Every call returns a `CallResult` with `requested_model`, `model_used`, `latency_s`,
  token counts, `cost_usd` (LiteLLM's price table; local models are $0) and
  `fallback_used`, so the policy below is measurable rather than assumed.
- The nine tests cover routing per task, unknown-task rejection, fallback on error,
  no-loop on fallback failure, no retry when primary == fallback, and cost/token reporting.

**Environment note:** this machine had no hosted provider key, so both routes ran on local
Ollama models. The token counts below are real; the dollar projection is labelled as a
projection at published list prices.

## 2. Results (10 inputs per task, `python measure.py`)

| Route | Model used | n | Fallbacks | Mean | Median | Max | Prompt tokens | Completion tokens | Measured cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| easy | `ollama/llama3.1:8b` | 10 | 0 | 2.55 s | 0.09 s | 17.05 s | 347 | 21 | $0.000000 |
| hard | `ollama/qwen2.5-coder:7b` | 10 | 0 | 7.88 s | 5.98 s | 17.92 s | 645 | 2236 | $0.000000 |

Notes on the numbers:

- The **first one or two calls per model include the model-load cost** (17 s and 18 s);
  warm easy calls settle at ~0.09 s and warm hard calls at 4–11 s. The medians are the
  honest "steady state" figures.
- Every easy answer is a single word (`Positive`/`Negative`/`Neutral`, 2 tokens); the hard
  model spends 180–300 tokens explaining each bug, which is where 99% of the output tokens
  come from.
- No fallback occurred — both local models answered every prompt.

**Hosted projection** (same measured tokens at published list prices; not an invoice):

| Role | Reference model | Price / 1M (in / out) | Cost for 10 runs |
| --- | --- | --- | ---: |
| easy | `gpt-4o-mini` | $0.15 / $0.60 | $0.000065 |
| hard | `gpt-4o` | $2.50 / $10.00 | $0.023973 |
| always strong (`gpt-4o` for all 20) | — | $2.50 / $10.00 | $0.025050 |

Routing eases this mix from $0.025050 to $0.024038 — a **~4% saving**. The saving is small
because the hard route's *output* (2 236 tokens at $10/1M = $0.022) dominates the bill;
the easy route's tokens are only 0.26% of an always-strong bill.

## 3. Recommended routing policy

1. **Keep the task split.** Easy classification stays on the cheap/fast model: 0.09 s
   median, 2-token answers, effectively free. Hard reasoning uses the code model. The split
   buys latency first and cost second.
2. **Cap hard output length.** The measured 4% saving comes almost entirely from not paying
   `gpt-4o` prices on easy traffic; the big lever is the hard route's 2 236 output tokens.
   A `max_tokens` cap (e.g. 220) and an answer format ("two sentences: bug, fix") would cut
   the hard bill by roughly 25–30% without touching routing.
3. **Use `gpt-4o-mini` for hard if a blind quality check passes.** At the measured token
   counts, hard on mini would be ~$0.0016 for 10 runs vs $0.024 on 4o — an order of
   magnitude. The local qwen2.5-coder answers passed a spot check (correct bug + fix in
   every sampled answer), so a mini trial is the first experiment to run.
4. **Keep the single fallback, and watch `fallback_used`.** A one-level fallback is cheap
   insurance; alert if the rate rises, because a silent fallback to the cheap model changes
   answer quality without changing the response shape.
5. **Re-measure after any prompt or model change.** The numbers above are one machine, one
   day; the policy is only as good as the last measurement.

## 4. What I learned

Treating model calls as team infrastructure means the routing table becomes a cost centre
you can measure, not an implementation detail: once every call returns its model, tokens,
latency and cost, "which model should answer this?" stops being a preference and becomes a
number. The surprising part was how little pure task-splitting saved in dollars (4%) while
it saved a lot in latency — the bill is dominated by output tokens on the hard route, so
the real levers are output caps and a cheaper model for the hard task, not the easy/hard
split itself. A fallback is only safe if it is bounded: capping it at one attempt and
recording `fallback_used` made it impossible to hide a provider outage behind a silent
retry loop. If this gateway grew into a team service, I would put the routing config and
the measurement table under review alongside the code, because a one-line model change
moves both the cost and the quality of every call that goes through it.
