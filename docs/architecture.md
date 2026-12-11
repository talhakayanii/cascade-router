# Architecture

```
src/cascade_router/
├── types.py               Request, Completion, Usage, Assessment
├── classify.py            complexity score + PII detection (no model calls)
├── policy.py              Tier, RouterConfig, YAML loading and validation, plan()
├── verify.py              Verifier protocol and the default checks
├── router.py              Router.route(): the cascade loop, Attempt, RouteResult
├── providers/
│   ├── base.py            Provider protocol, ProviderError
│   ├── openai_compatible.py   local servers (MLX, Ollama, vLLM ...) over httpx
│   └── anthropic.py       Claude via the official SDK
├── cli.py                 explain / run / bench
└── default_config.yaml
```

## Request lifecycle

1. **`classify.assess(request)`** returns an `Assessment`:
   - `complexity` (1–5): starts at 1 and adds points for long input, reasoning
     vocabulary (graded by how many distinct cues appear), coding tasks, inline
     code and multi-part questions. Simple task verbs such as *translate* or
     *summarize* take a point off. The result is clamped to 1–5.
   - `private`: true if the caller asked for it or any PII detector matched.
   - `reasons`: the human-readable signals behind both.
2. **`RouterConfig.plan(assessment)`** filters tiers to local-only when
   private, starts at the first tier whose `max_complexity` covers the score
   (or the last tier if none does), and truncates to `max_attempts`.
3. **`Router.route()`** walks the plan. For each tier it calls the provider,
   times the call, prices the usage, and runs every verifier. The first
   attempt with no failures and no error is returned. Otherwise the loop moves
   to the next tier.
4. The **`RouteResult`** carries the assessment, every `Attempt`, and the
   winning `Completion` (or `None`).

## Extension points

| Want to...                    | Do this                                                         |
|-------------------------------|-----------------------------------------------------------------|
| Add a model                   | Add a tier to the YAML config                                   |
| Add a provider type           | Implement `complete(request) -> Completion`, pass it to `Router(providers={...})` |
| Add a quality check           | Implement `Verifier` and pass `verifiers=` to `Router`          |
| Replace the classifier        | Wrap `Router` and override `explain()`                          |

## Testing approach

- Providers are tested against `httpx.MockTransport` and a fake SDK client,
  so the suite runs offline and asserts the exact request shape sent.
- The router is tested with scripted providers that return queued
  completions or raise, which covers escalation, error handling and the
  privacy guarantee deterministically.
- The labelled benchmark set doubles as a regression test for the classifier.
