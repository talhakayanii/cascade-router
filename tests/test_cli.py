import io
import json
from pathlib import Path

import pytest

from cascade_router.cli import main


def run_cli(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


def test_explain_simple_prompt() -> None:
    code, output = run_cli("explain", "What is the capital of France?")
    assert code == 0
    assert "complexity: 1/5" in output
    assert "1. local-mlx" in output


def test_explain_private_prompt_stays_local() -> None:
    code, output = run_cli("explain", "Email bilal@example.com the contract")
    assert code == 0
    assert "private:    yes" in output
    assert "claude" not in output.split("plan:")[1]


def test_bench_reports_distribution(tmp_path: Path) -> None:
    dataset = tmp_path / "prompts.jsonl"
    rows = [
        {"prompt": "Translate 'hello' to Urdu."},
        {"prompt": "Design a sharded queue, analyze trade-offs, prove ordering guarantees."},
        {"prompt": "Summarize my notes", "private": True},
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in rows))

    code, output = run_cli("bench", str(dataset))
    assert code == 0
    assert "prompts: 3" in output
    assert "private (kept local): 1" in output
    assert "saving" in output


def test_bench_rejects_bad_rows(tmp_path: Path) -> None:
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text('{"text": "missing prompt key"}\n')
    with pytest.raises(SystemExit, match="bad row"):
        run_cli("bench", str(dataset))


def test_bad_config_exits_with_code_2(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("tiers: []\n")
    code, _ = run_cli("-c", str(config), "explain", "hi")
    assert code == 2


def test_run_json_with_unreachable_local_tier(tmp_path: Path) -> None:
    config = tmp_path / "local-only.yaml"
    config.write_text(
        "tiers:\n"
        "  - name: local\n"
        "    provider: openai_compatible\n"
        "    model: m\n"
        "    local: true\n"
        "    options: {base_url: 'http://127.0.0.1:9/v1', timeout: 1}\n"
    )
    code, output = run_cli("-c", str(config), "run", "--json", "hi")
    payload = json.loads(output)
    assert code == 1
    assert payload["ok"] is False
    assert payload["attempts"][0]["tier"] == "local"
    assert payload["attempts"][0]["error"]
