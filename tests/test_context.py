from copy import deepcopy
import json

import pytest

from src.agent import append_turn, build_initial_messages, select_history
from src.protocol import OBSERVATION_PREFIX, SYSTEM_PROMPT
from tests.helpers import call, final

TOOLS = [{"name": "search", "description": "关键词", "parameters": {"top_k": "integer"}}]
INITIAL = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]
RAW = call("calculate", expression="2*3")
OBS = {"kind": "tool_result", "tool": "calculate", "ok": True, "data": {"value": 6.0}}
HISTORY = INITIAL + [{"role": role, "content": f"{role}-{n}"}
                     for n in range(3) for role in ("assistant", "user")]


def test_initial_roles():
    assert [m["role"] for m in build_initial_messages("q", TOOLS)] == ["system", "user"]


def test_prompt_template():
    assert build_initial_messages("q", [])[0]["content"] == SYSTEM_PROMPT + "[]"


def test_unmodified_question():
    assert build_initial_messages("  test\n", TOOLS)[1] == {"role": "user", "content": "  test\n"}


def test_dynamic_tool_descriptions():
    original = deepcopy(TOOLS)
    messages = build_initial_messages("q", original)
    assert original == TOOLS
    assert messages[0]["content"] == SYSTEM_PROMPT + json.dumps(TOOLS, ensure_ascii=False, sort_keys=True)


def test_reject_invalid_questions():
    for question in ("  ", None, 12):
        with pytest.raises(ValueError):
            build_initial_messages(question, TOOLS)


def test_append_keeps_previous_messages():
    assert append_turn(deepcopy(INITIAL), RAW, OBS)[:2] == INITIAL


def test_append_raw_action():
    assert append_turn(deepcopy(INITIAL), RAW, OBS)[2] == {"role": "assistant", "content": RAW}


@pytest.mark.parametrize("obs", [OBS, {"kind": "protocol_error", "error": {"message": "格式错误"}}])
def test_append_observation_as_data(obs):
    result = append_turn(deepcopy(INITIAL), RAW, deepcopy(obs))
    assert len(result) == 4
    assert result[-1] == {"role": "user", "content": OBSERVATION_PREFIX + json.dumps(
        obs, ensure_ascii=False, sort_keys=True)}


def test_final_has_no_observation_and_does_not_mutate():
    previous = deepcopy(INITIAL)
    result = append_turn(previous, final(), None)
    assert result == INITIAL + [{"role": "assistant", "content": final()}]
    result[0]["content"] = "changed"
    assert previous == INITIAL


def test_full_history():
    assert select_history(deepcopy(HISTORY), "full") == HISTORY


def test_full_history_is_a_copy():
    history = deepcopy(HISTORY)
    select_history(history, "full")[0]["content"] = "changed"
    assert history == HISTORY


def test_last_turn():
    assert select_history(deepcopy(HISTORY), "last") == INITIAL + HISTORY[-2:]


def test_last_does_not_destroy_history():
    history = deepcopy(HISTORY)
    select_history(history, "last")[-1]["content"] = "changed"
    assert history == HISTORY


def test_no_repeated_initial_messages_and_unknown_mode():
    assert select_history(deepcopy(INITIAL), "last") == INITIAL
    with pytest.raises(ValueError):
        select_history(deepcopy(HISTORY), "unknown")
