# cascade-router

[![CI](https://github.com/talhakayanii/cascade-router/actions/workflows/ci.yml/badge.svg)](https://github.com/talhakayanii/cascade-router/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Typed](https://img.shields.io/badge/mypy-strict-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Send each LLM request to the cheapest model that can handle it, keep personal data on your own machine, and escalate automatically when an answer fails verification.**

Most prompts an application sends are easy: translate this, extract that, classify this review. Sending all of them to a frontier model is slow and expensive. Sending all of them to a small local model fails on the hard ones. `cascade-router` sits in between:

1. **Classify** the request: a 1–5 complexity score and a scan for personal data. No model call, so it runs in microseconds and every decision comes with its reasons.
2. **Plan** a path through your tiers, starting at the cheapest one that can handle that complexity. Requests with personal data only ever see local tiers.
3. **Verify** each answer with cheap deterministic checks: empty, truncated, refused, or invalid JSON for the requested schema.
4. **Escalate** to the next tier when a check fails or a provider is down, and return a full trace of every attempt with latency, tokens and cost.

```mermaid
flowchart LR
    R[Request] --> C{Classify<br/>complexity + PII}
    C -->|private| L[Local tier only]
    C -->|score 1-2| T1[local-mlx]
    C -->|score 3| T2[claude-fast]
    C -->|score 4-5| T3[claude-deep]
    T1 --> V{Verify}
    T2 --> V
    T3 --> V
    L --> V
    V -->|pass| A[Answer + trace]
    V -->|fail| E[Next tier] --> V
```

## Features

- **Local-first:** works with any OpenAI-compatible local server: [`mlx_lm.server`](https://github.com/ml-explore/mlx-lm) on Apple silicon, Ollama, LM Studio, llama.cpp, vLLM.
- **Privacy by default:** detects emails, phone numbers, Pakistani CNICs, US SSNs, IBANs, card numbers (Luhn-checked), API keys and private keys. Any match pins the request to local tiers. Callers can also force it with `private=True`.
- **Structured output:** pass a JSON Schema. Claude tiers use native structured outputs; local tiers get a schema instruction, and the answer is validated either way.
- **Explainable routing:** `explain` shows the score, the signals behind it, and the tier plan, without calling a model.
- **Full trace:** every attempt records tier, model, latency, tokens, USD cost and why it failed.
- **Config, not code:** tiers live in YAML. Add a model, change prices or move thresholds without touching Python.
- **Tested and typed:** 69 tests, 95% coverage, `mypy --strict`, CI on Python 3.10–3.13.

## Quick start

```bash
git clone https://github.com/talhakayanii/cascade-router.git
cd cascade-router
uv sync            # or: pip install -e .
```

See how a prompt would be routed. This needs no models and no API key:

```console
$ cascade-router explain "Design a multi-tenant RAG system. Analyze the trade-offs between per-tenant and shared indexes, and evaluate the cost at 10M documents."
complexity: 4/5
private:    no
  - heavy reasoning cues: analyze, design, evaluate, trade-offs
plan:
  1. claude-deep (claude-opus-5-5, cloud)

$ cascade-router explain "Draft a reminder to fatima@example.com about Friday's demo."
complexity: 1/5
private:    yes
  - no complexity signals
  - sensitive data: email
plan:
  1. local-mlx (mlx-community/Qwen2.5-7B-Instruct-4bit, local)
```

To actually run prompts, start a local model and give the SDK credentials:

```bash
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit   # serves on :8080
export ANTHROPIC_API_KEY=...                                   # or: ant auth login

cascade-router run "Translate 'see you tomorrow' into Urdu."
cascade-router run --json "Explain the CAP theorem"     # full trace as JSON
cascade-router run --schema person.schema.json "Extract the name and age: Ali is 31."
echo "long prompt..." | cascade-router run -              # read from stdin
```

The per-attempt trace goes to stderr, so the answer on stdout stays pipeable. For example, when the local model returns nothing and the request escalates:

```text
[local-mlx] 412 ms, $0.00000: non_empty: empty response
[claude-fast] 1830 ms, $0.00512: ok
```

## Python API

```python
from cascade_router import Request, Router, load_config

router = Router(load_config())                # or load_config("my-tiers.yaml")

result = router.route(Request(prompt="Classify this review: 'Late, but tasty.'"))
print(result.text)            # the verified answer
print(result.tier)            # which tier produced it
print(result.escalations)     # how many tiers failed first
print(result.cost_usd)        # total across all attempts
for attempt in result.attempts:
    print(attempt.tier, attempt.latency_ms, attempt.failures, attempt.error)
```

Plug in your own checks by implementing the `Verifier` protocol: a `name` and a `check(request, completion)` method that returns a failure reason or `None`.

```python
from cascade_router.verify import default_verifiers

class MaxWords:
    name = "max_words"
    def check(self, request, completion):
        return "too long" if len(completion.text.split()) > 150 else None

router = Router(load_config(), verifiers=(*default_verifiers(), MaxWords()))
```

## Configuration

Tiers are listed cheapest first. `max_complexity` is the highest score a tier is tried *first* for; tiers above it remain available for escalation.

```yaml
max_attempts: 3

tiers:
  - name: local-mlx
    provider: openai_compatible       # MLX, Ollama, LM Studio, vLLM ...
    model: mlx-community/Qwen2.5-7B-Instruct-4bit
    local: true                       # only local tiers may see private data
    max_complexity: 2
    options:
      base_url: http://localhost:8080/v1
      timeout: 120

  - name: claude-fast
    provider: anthropic
    model: claude-opus-5-5
    max_complexity: 3
    input_cost_per_mtok: 4.0
    output_cost_per_mtok: 20.0
    options:
      effort: low                     # fewer thinking tokens for routine work

  - name: claude-deep
    provider: anthropic
    model: claude-opus-5-5
    max_complexity: 5
    input_cost_per_mtok: 4.0
    output_cost_per_mtok: 20.0
    options:
      effort: high
```

The bundled default ([`default_config.yaml`](src/cascade_router/default_config.yaml)) uses the same Claude model at two effort levels instead of two different models. Lower effort on a strong model often matches a weaker model at high effort, and staying on one model keeps a single prompt-cache namespace. Swap in whatever tiers suit your workload. Configs are validated on load, so mistakes like unordered tiers, duplicate names, unknown providers or negative prices fail fast with a clear message.

## Benchmark

[`bench/prompts.jsonl`](bench/prompts.jsonl) holds 40 labelled prompts: simple lookups, everyday coding questions, hard design and debugging tasks, and prompts with personal data. `bench` dry-runs the router over them:

```console
$ cascade-router bench bench/prompts.jsonl
prompts: 40
private (kept local): 7

complexity distribution:
  1:   22
  2:    9
  3:    2
  4:    7
  5:    0

first tier tried:
  local-mlx          32  (80%)
  claude-fast         1  (2%)
  claude-deep         7  (18%)

estimated cost, assuming 500 output tokens and that the first tier succeeds:
  always claude-deep  $0.4036
  cascade-router      $0.0812
  saving              80%
```

All 7 sensitive prompts stayed local, and every hard prompt went straight to the strongest tier. **Read the cost figure as an upper bound:** it is an estimate from token counts, not a measurement against live models. Every escalation adds the cost of the failed attempt, so real savings depend on how often your local model passes verification. The labels also back a regression test ([`tests/test_classify.py`](tests/test_classify.py)), so classifier changes that misroute these prompts fail CI.

## Design decisions

- **Heuristic classifier instead of an LLM judge.** A model call to decide which model to call adds latency and cost to every request. Regex signals are crude, but they are free, deterministic and explainable, and verification plus escalation catches the cases they get wrong. The classifier is one function, so it can be replaced with a learned one.
- **Verification is deterministic.** The default checks catch the failures small models actually produce (empty output, truncation, refusals, broken JSON) without a second model call. Semantic checks, such as an LLM judge, can be added as custom verifiers where the cost is justified.
- **Privacy overrides capability.** A private request that the local model fails comes back as *no answer*, not a silent upload to the cloud. Leaking data is worse than failing.
- **Provider errors escalate.** If the local server is down, requests still get answered by the next allowed tier.
- **Refusal fallback on Claude tiers.** Requests use the API's server-side fallback (`fallbacks: "default"`), so a safety decline is retried on Anthropic's recommended fallback model inside the same call.

More detail in [docs/architecture.md](docs/architecture.md).

## Development

```bash
uv sync
uv run pytest --cov=cascade_router
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## Roadmap

- Async router and concurrent batch routing
- Learned classifier trained on routing traces
- Live benchmark against real models, measuring pass rate per tier
- OpenTelemetry spans for each attempt

## License

[MIT](LICENSE)
