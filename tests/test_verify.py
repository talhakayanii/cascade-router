import pytest

from cascade_router.types import Completion, Request
from cascade_router.verify import (
    JsonSchemaVerifier,
    NonEmpty,
    NoRefusal,
    NotTruncated,
    default_verifiers,
    parse_json_answer,
    run_verifiers,
)

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}


def done(text: str, stop: str | None = "end_turn") -> Completion:
    return Completion(text=text, model="m", stop_reason=stop)


def test_non_empty() -> None:
    req = Request(prompt="x")
    assert NonEmpty().check(req, done("  \n")) == "empty response"
    assert NonEmpty().check(req, done("ok")) is None


@pytest.mark.parametrize("stop", ["max_tokens", "length"])
def test_truncation_is_detected(stop: str) -> None:
    assert NotTruncated().check(Request(prompt="x"), done("partial", stop)) is not None


@pytest.mark.parametrize(
    "completion",
    [
        done("", "refusal"),
        done("I'm sorry, but I can't help with that."),
        done("As an AI language model, I cannot do this."),
    ],
)
def test_refusals_are_detected(completion: Completion) -> None:
    assert NoRefusal().check(Request(prompt="x"), completion) is not None


def test_apology_mid_answer_is_not_a_refusal() -> None:
    text = "The fix is to retry. I'm sorry the docs are unclear on this."
    assert NoRefusal().check(Request(prompt="x"), done(text)) is None


def test_json_schema_skipped_without_schema() -> None:
    assert JsonSchemaVerifier().check(Request(prompt="x"), done("not json")) is None


def test_json_schema_accepts_valid_and_fenced_json() -> None:
    req = Request(prompt="x", json_schema=SCHEMA)
    assert JsonSchemaVerifier().check(req, done('{"name": "Ali", "age": 30}')) is None
    fenced = '```json\n{"name": "Ali", "age": 30}\n```'
    assert JsonSchemaVerifier().check(req, done(fenced)) is None


def test_json_schema_reports_bad_json() -> None:
    req = Request(prompt="x", json_schema=SCHEMA)
    reason = JsonSchemaVerifier().check(req, done("{name: Ali}"))
    assert reason is not None
    assert reason.startswith("invalid JSON")


def test_json_schema_reports_path_of_violation() -> None:
    req = Request(prompt="x", json_schema=SCHEMA)
    reason = JsonSchemaVerifier().check(req, done('{"name": "Ali", "age": "thirty"}'))
    assert reason is not None
    assert "age" in reason


def test_parse_json_answer_plain() -> None:
    assert parse_json_answer("[1, 2]") == [1, 2]


def test_run_verifiers_collects_all_failures() -> None:
    req = Request(prompt="x", json_schema=SCHEMA)
    failures = run_verifiers(default_verifiers(), req, done("", "max_tokens"))
    names = [f.split(":")[0] for f in failures]
    assert names == ["non_empty", "not_truncated", "json_schema"]
