import pytest

from src.protocol import FinalAnswer, ToolCall, parse_action
from tests.helpers import call, final


def test_search_action():
    raw = call("search", query="Aster quota", top_k=3)
    assert parse_action(raw) == ToolCall("search", {"query": "Aster quota", "top_k": 3})


def test_tool_validation_belongs_to_registry():
    assert parse_action(call("unlisted", a=[1, 2])) == ToolCall("unlisted", {"a": [1, 2]})


def test_final_preserves_source_order():
    assert parse_action(final("13", ["b", "a"])) == FinalAnswer("13", ("b", "a"))


def test_empty_citations():
    assert parse_action(final("UNKNOWN")) == FinalAnswer("UNKNOWN", ())


@pytest.mark.parametrize("bad_inputs", [
    ["not JSON", "", "[]", None, 42],
    ["```json\n" + final() + "\n```", final() + final(), "answer: " + final()],
    ['{"type":"tool_call","tool":"search"}', call(" "),
     '{"type":"tool_call","tool":"x","arguments":[]}', '{"type":"final","answer":"x"}'],
    [final(" "), final("x", [" "]), final("x", [4]), final("x", ["p", "p"]),
     '{"type":"final","answer":"x","citations":"p"}'],
    ['{"type":"execute","tool":"search","arguments":{}}',
     '{"type":"tool_call","tool":"x","arguments":{},"answer":42}',
     '{"type":"final","answer":"x","citations":[],"tool":"x"}'],
    ['{"type":"final","answer":"first","answer":"second","citations":[]}',
     '{"type":"tool_call","tool":"x","arguments":{"n":1,"n":2}}',
     call("x", n=float("nan")), call("x", n=float("inf"))],
], ids=["malformed", "extra-text", "missing-or-wrong-fields", "bad-answer-or-sources",
        "unknown-or-mixed-action", "duplicate-or-nonfinite"])
def test_rejects_invalid_actions(bad_inputs):
    for raw in bad_inputs:
        with pytest.raises(ValueError):
            parse_action(raw)
