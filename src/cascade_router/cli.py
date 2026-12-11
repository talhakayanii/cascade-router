"""Command-line interface: ``cascade-router explain | run | bench``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from cascade_router.classify import estimate_tokens
from cascade_router.policy import ConfigError, RouterConfig, load_config
from cascade_router.router import Router
from cascade_router.types import Request, Usage


def _read_prompt(value: str) -> str:
    return sys.stdin.read() if value == "-" else value


def _request(args: argparse.Namespace) -> Request:
    schema = json.loads(Path(args.schema).read_text()) if args.schema else None
    return Request(
        prompt=_read_prompt(args.prompt),
        system=args.system,
        json_schema=schema,
        max_tokens=args.max_tokens,
        private=args.private,
    )


def cmd_explain(router: Router, args: argparse.Namespace, out: TextIO) -> int:
    assessment, plan = router.explain(_request(args))
    print(f"complexity: {assessment.complexity}/5", file=out)
    print(f"private:    {'yes' if assessment.private else 'no'}", file=out)
    for reason in assessment.reasons:
        print(f"  - {reason}", file=out)
    print("plan:", file=out)
    if not plan:
        print("  (no tier allowed: private request and no local tier configured)", file=out)
    for i, tier in enumerate(plan, 1):
        where = "local" if tier.local else "cloud"
        print(f"  {i}. {tier.name} ({tier.model}, {where})", file=out)
    return 0


def cmd_run(router: Router, args: argparse.Namespace, out: TextIO) -> int:
    result = router.route(_request(args))
    if args.json:
        payload: dict[str, Any] = {
            "ok": result.ok,
            "text": result.text,
            "tier": result.tier,
            "escalations": result.escalations,
            "cost_usd": round(result.cost_usd, 6),
            "latency_ms": round(result.latency_ms, 1),
            "assessment": asdict(result.assessment),
            "attempts": [asdict(a) | {"passed": a.passed} for a in result.attempts],
        }
        print(json.dumps(payload, indent=2), file=out)
    else:
        for a in result.attempts:
            status = "ok" if a.passed else (a.error or "; ".join(a.failures))
            print(
                f"[{a.tier}] {a.latency_ms:.0f} ms, ${a.cost_usd:.5f}: {status}",
                file=sys.stderr,
            )
        if result.ok:
            print(result.text, file=out)
    if not result.ok:
        print("no tier produced a verified answer", file=sys.stderr)
        return 1
    return 0


def _load_prompts(path: Path) -> list[Request]:
    requests = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            requests.append(Request(prompt=row["prompt"], private=bool(row.get("private", False))))
        except (json.JSONDecodeError, KeyError) as exc:
            raise SystemExit(f"{path}:{line_no}: bad row ({exc})") from exc
    return requests


def cmd_bench(router: Router, args: argparse.Namespace, out: TextIO) -> int:
    """Dry-run the classifier over a dataset and estimate cost against a single-tier baseline."""
    config: RouterConfig = router.config
    requests = _load_prompts(Path(args.dataset))
    top = config.tiers[-1]
    first_tiers: Counter[str] = Counter()
    complexities: Counter[int] = Counter()
    routed_cost = baseline_cost = 0.0
    private = blocked = 0

    for request in requests:
        assessment, plan = router.explain(request)
        complexities[assessment.complexity] += 1
        private += assessment.private
        usage = Usage(estimate_tokens(request.prompt), args.output_tokens)
        baseline_cost += top.cost(usage)
        if not plan:
            blocked += 1
            continue
        first_tiers[plan[0].name] += 1
        routed_cost += plan[0].cost(usage)

    n = len(requests)
    print(f"prompts: {n}", file=out)
    print(f"private (kept local): {private}", file=out)
    if blocked:
        print(f"blocked (private, no local tier): {blocked}", file=out)
    print("\ncomplexity distribution:", file=out)
    for level in range(1, 6):
        print(f"  {level}: {complexities[level]:>4}", file=out)
    print("\nfirst tier tried:", file=out)
    for tier in config.tiers:
        count = first_tiers[tier.name]
        share = 100 * count / n if n else 0
        print(f"  {tier.name:<16} {count:>4}  ({share:.0f}%)", file=out)
    print(
        f"\nestimated cost, assuming {args.output_tokens} output tokens and that the first "
        "tier succeeds:",
        file=out,
    )
    print(f"  always {top.name:<12} ${baseline_cost:.4f}", file=out)
    print(f"  cascade-router      ${routed_cost:.4f}", file=out)
    if baseline_cost:
        print(f"  saving              {100 * (1 - routed_cost / baseline_cost):.0f}%", file=out)
    return 0


def _add_request_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("prompt", help="prompt text, or '-' to read from stdin")
    p.add_argument("--system", help="system prompt")
    p.add_argument("--schema", help="path to a JSON Schema the answer must match")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--private", action="store_true", help="never leave this machine")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cascade-router",
        description="Route prompts between local and cloud LLMs.",
    )
    parser.add_argument("-c", "--config", help="router YAML config (default: bundled)")
    parser.add_argument("-v", "--verbose", action="store_true", help="log routing decisions")
    sub = parser.add_subparsers(dest="command", required=True)

    explain = sub.add_parser("explain", help="show how a prompt would be routed")
    _add_request_args(explain)
    explain.set_defaults(func=cmd_explain)

    run = sub.add_parser("run", help="route a prompt and print the answer")
    _add_request_args(run)
    run.add_argument("--json", action="store_true", help="print the full trace as JSON")
    run.set_defaults(func=cmd_run)

    bench = sub.add_parser("bench", help="dry-run routing over a JSONL dataset")
    bench.add_argument("dataset", help='JSONL file with {"prompt": ..., "private": ...} rows')
    bench.add_argument(
        "--output-tokens", type=int, default=500, help="assumed output tokens per answer"
    )
    bench.set_defaults(func=cmd_bench)
    return parser


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    code: int = args.func(Router(config), args, out or sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
