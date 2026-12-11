"""Route a few prompts with the default config.

Prerequisites:
    pip install mlx-lm && mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit
    export ANTHROPIC_API_KEY=...   (or `ant auth login`)

Run:
    python examples/basic_usage.py
"""

from cascade_router import Request, Router, load_config

router = Router(load_config())

prompts = [
    Request(prompt="Translate 'see you tomorrow' into Urdu."),
    Request(prompt="Draft a reminder to fatima@example.com about Friday's demo."),
    Request(
        prompt="Design a caching layer for a RAG service and analyze the trade-offs "
        "between semantic and exact-match caching.",
    ),
    Request(
        prompt="Extract the company and role from: 'I joined Arbisoft as an ML engineer.'",
        json_schema={
            "type": "object",
            "properties": {"company": {"type": "string"}, "role": {"type": "string"}},
            "required": ["company", "role"],
            "additionalProperties": False,
        },
    ),
]

for request in prompts:
    result = router.route(request)
    path = " -> ".join(a.tier for a in result.attempts) or "(no tier allowed)"
    print(f"\n> {request.prompt[:60]}")
    print(f"  complexity {result.assessment.complexity}, private={result.assessment.private}")
    print(f"  path: {path}  cost: ${result.cost_usd:.5f}  latency: {result.latency_ms:.0f} ms")
    print(f"  answer: {result.text if result.ok else 'no verified answer'}")
