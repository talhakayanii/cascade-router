import pytest

from cascade_router.classify import assess, detect_pii, estimate_tokens, score_complexity
from cascade_router.types import Request


def test_trivial_prompt_scores_lowest() -> None:
    score, reasons = score_complexity("What is the capital of France?")
    assert score == 1
    assert reasons


def test_hard_coding_prompt_scores_high() -> None:
    prompt = (
        "Design and implement a lock-free queue in C++. Analyze the trade-offs "
        "versus a mutex-based queue, prove it is linearizable, and list the edge cases.\n"
        "```cpp\ntemplate <typename T> class Queue;\n```"
    )
    score, reasons = score_complexity(prompt)
    assert score >= 4
    assert any("coding" in r for r in reasons)


def test_long_input_raises_score() -> None:
    short, _ = score_complexity("Summarize this.")
    long, reasons = score_complexity("Summarize this. " + "word " * 8000)
    assert long > short
    assert any("long input" in r for r in reasons)


def test_score_is_clamped() -> None:
    prompt = (
        "Design, analyze, optimize, compare and evaluate the architecture step by step. "
        "Implement it, debug the race condition, refactor.\n```py\ndef f(): pass\n```\n"
        "1. a\n2. b\n3. c\n" + "x " * 30000
    )
    score, _ = score_complexity(prompt)
    assert score == 5


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("mail me at ali.khan@example.com", "email"),
        ("my CNIC is 35202-1234567-1", "cnic"),
        ("SSN 123-45-6789", "ssn"),
        ("key sk-abcdefghijklmnopqrstuvwxyz123456", "api_key"),
        ("card 4111 1111 1111 1111", "credit_card"),
        ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
    ],
)
def test_detects_pii(text: str, kind: str) -> None:
    assert kind in detect_pii(text)


def test_card_number_must_pass_luhn() -> None:
    assert "credit_card" not in detect_pii("order 4111 1111 1111 1112")


def test_clean_text_has_no_pii() -> None:
    assert detect_pii("Explain how a B-tree works.") == ()


def test_pii_forces_private() -> None:
    result = assess(Request(prompt="Draft a reply to sara@example.org"))
    assert result.private
    assert result.pii == ("email",)


def test_caller_can_force_private() -> None:
    result = assess(Request(prompt="hello", private=True))
    assert result.private
    assert result.pii == ()


def test_estimate_tokens_never_zero() -> None:
    assert estimate_tokens("") == 1
