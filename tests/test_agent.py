import json
from unittest.mock import Mock

import pytest

from src import agent
from src.agent import Agent
from src.protocol import FinalAnswer, OBSERVATION_PREFIX, ToolCall
from src.tools import Document, build_registry
from tests.helpers import QueueModel, call, final

READ = call(document_id="p")
CALC = call("calculate", expression="8*19")
DONE = final("152", ["p", "price"])
BAD = "not JSON"
ERROR = {"kind": "protocol_error", "error": {"code": "invalid_action", "message": "bad response"}}


@pytest.fixture
def registry():
    tools = build_registry([Document("p", "Policy", "quota 8"), Document("price", "Rate", "cost 19")])
    tools.execute = Mock(wraps=tools.execute)
    return tools


@pytest.fixture
def loop(monkeypatch, registry):
    """Test the execution loop independently of Tasks 1 and 2."""
    actions = {
        READ: ToolCall("read_document", {"document_id": "p"}),
        CALC: ToolCall("calculate", {"expression": "8*19"}),
        DONE: FinalAnswer("152", ("p", "price")),
        call("unknown"): ToolCall("unknown", {}),
        call("search", query="x"): ToolCall("search", {"query": "x"}),
        call("calculate", expression="1/0"): ToolCall("calculate", {"expression": "1/0"}),
    }

    def parse(raw):
        if raw not in actions:
            raise ValueError("bad response")
        return actions[raw]

    def initial(question, descriptions):
        return [{"role": "system", "content": "testing"}, {"role": "user", "content": question}]

    def append(messages, raw, observation):
        pair = [{"role": "assistant", "content": raw}]
        if observation is not None:
            pair.append({"role": "user", "content": json.dumps(observation)})
        return messages + pair

    monkeypatch.setattr(agent, "parse_action", parse)
    monkeypatch.setattr(agent, "build_initial_messages", initial)
    monkeypatch.setattr(agent, "select_history", lambda messages, mode: messages.copy())
    monkeypatch.setattr(agent, "append_turn", append)

    def run(*replies, steps=8):
        model = QueueModel(replies)
        result = Agent(model, registry, max_steps=steps).run("question")
        return result, model

    return run


def test_completed_status(loop):
    run, _ = loop(DONE)
    assert run.status == "completed" and run.answer == "152"


def test_final_sources_and_no_observation(loop):
    run, _ = loop(DONE)
    assert run.citations == ["p", "price"] and run.steps[0].observation is None


def test_final_stops_immediately(loop, registry):
    run, model = loop(DONE, CALC)
    assert len(model.calls) == run.model_calls == 1
    registry.execute.assert_not_called()


def test_correct_tool_and_arguments(loop, registry):
    loop(READ, DONE)
    registry.execute.assert_called_once_with(ToolCall("read_document", {"document_id": "p"}))


def test_tool_result_recorded(loop):
    run, _ = loop(READ, DONE)
    assert run.steps[0].observation["data"] == {"id": "p", "title": "Policy", "text": "quota 8"}


def test_raw_action_reaches_model(loop):
    _, model = loop(CALC, DONE)
    assert model.calls[1][-2] == {"role": "assistant", "content": CALC}


def test_tool_output_reaches_model(loop):
    _, model = loop(CALC, DONE)
    assert json.loads(model.calls[1][-1]["content"])["data"] == {"value": 152.0}


def test_multiple_actual_calls(loop, registry):
    loop(READ, CALC, DONE)
    assert [c.args[0].tool for c in registry.execute.call_args_list] == ["read_document", "calculate"]


def test_full_request_sequence(loop):
    _, model = loop(READ, CALC, DONE)
    assert [len(messages) for messages in model.calls] == [2, 4, 6]
    assert model.calls[-1][1]["content"] == "question"


def test_full_history_preserves_earlier_results(loop):
    _, model = loop(READ, CALC, DONE)
    assert json.loads(model.calls[2][3]["content"])["data"]["text"] == "quota 8"
    assert json.loads(model.calls[2][5]["content"])["data"]["value"] == 152.0


def test_bad_format_skips_execution(loop, registry):
    loop(BAD, DONE)
    registry.execute.assert_not_called()


def test_error_shape(loop):
    run, _ = loop(BAD, DONE)
    assert run.steps[0].raw == BAD and run.steps[0].observation == ERROR


def test_error_reaches_next_request(loop):
    _, model = loop(BAD, DONE)
    assert json.loads(model.calls[1][-1]["content"]) == ERROR


def test_error_recovery(loop):
    run, _ = loop(BAD, BAD, CALC, DONE)
    assert run.status == "completed" and run.model_calls == 4
    assert run.steps[2].observation["ok"]


@pytest.mark.parametrize("bad,code", [
    (call("unknown"), "unknown_tool"),
    (call("search", query="x"), "invalid_arguments"),
    (call("calculate", expression="1/0"), "execution_error"),
])
def test_tool_failure_recovery(loop, bad, code):
    run, model = loop(bad, READ, DONE)
    obs = run.steps[0].observation
    assert not obs["ok"] and obs["kind"] == "tool_result" and obs["error"]["code"] == code
    assert json.loads(model.calls[1][-1]["content"]) == obs
    assert run.status == "completed" and run.steps[1].observation["ok"]


@pytest.mark.parametrize("first", [READ, BAD, call("unknown")])
def test_every_response_consumes_budget(loop, first):
    run, model = loop(first, DONE, steps=1)
    assert len(run.steps) == len(model.calls) == run.model_calls == 1
    assert run.status == "step_limit" and run.answer is None and run.citations == []
    assert len(run.messages) == 4


def test_final_at_the_limit_counts(loop):
    run, model = loop(READ, DONE, steps=2)
    assert run.status == "completed" and run.model_calls == len(model.calls) == 2


@pytest.mark.parametrize("failure", [RuntimeError("offline"), None])
def test_failed_call_has_no_step(loop, failure):
    run, model = loop(READ, failure, DONE)
    assert run.status == "model_error" and run.error and run.answer is None
    assert len(model.calls) == run.model_calls == 2 and len(run.steps) == 1
    assert len(run.messages) == 4 and run.steps[0].observation["ok"]


def test_interrupt_propagates(loop):
    with pytest.raises(KeyboardInterrupt):
        loop(KeyboardInterrupt())


def test_numbering_and_raw_responses(loop):
    run, _ = loop(BAD, CALC, DONE)
    assert [(step.index, step.raw) for step in run.steps] == [(1, BAD), (2, CALC), (3, DONE)]


def test_full_trace_includes_final(loop):
    run, _ = loop(READ, DONE)
    assert run.question == "question" and len(run.messages) == 5
    assert run.messages[-1] == {"role": "assistant", "content": DONE}


def test_separate_questions(loop, registry):
    model = QueueModel([READ, DONE, DONE])
    student = Agent(model, registry)
    first = student.run("first")
    second = student.run("second")
    assert len(model.calls[-1]) == 2 and "first" not in str(second.messages)
    assert second.model_calls == 1 and first.model_calls == 2


# Integration with Tasks 1 and 2
@pytest.mark.parametrize("order", [("p", "price"), ("price", "p")])
def test_two_valid_paths(registry, order):
    model = QueueModel([call(document_id=doc) for doc in order] + [CALC, DONE])
    run = Agent(model, registry).run("Compute the cost")
    assert run.status == "completed" and run.answer == "152" and run.citations == ["p", "price"]
    assert len(model.calls) == 4 and registry.execute.call_count == 3
    for i, step in enumerate(run.steps[:-1]):
        content = model.calls[i + 1][-1]["content"]
        assert content.startswith(OBSERVATION_PREFIX)
        assert json.loads(content.removeprefix(OBSERVATION_PREFIX)) == step.observation
    assert [s.observation["data"]["id"] for s in run.steps[:2]] == list(order)
    assert run.steps[2].observation["data"]["value"] == 152.0


def test_trimmed_requests_preserve_full_trace(registry):
    model = QueueModel([READ, CALC, DONE])
    run = Agent(model, registry, history_mode="last").run("q")
    assert len(model.calls[2]) == 4 and len(run.messages) == 7
    assert model.calls[2] == run.messages[:2] + run.messages[4:6]
    assert "quota 8" in run.messages[3]["content"]
