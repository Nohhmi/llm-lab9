import json

import pytest

from src.agent import Agent
from src.memory import MEMORY_PREFIX, WorkingMemory
from src.protocol import ToolCall
from src.tools import Document, build_registry
from tests.helpers import QueueModel, call, final

DOCS = [Document(name, f"Doc {name}", f"info {name}") for name in ("a", "b", "c", "d")]
TOOLS = build_registry(DOCS)
READ = ToolCall("read_document", {"document_id": "a"})
CALC = ToolCall("calculate", {"expression": "3*7"})
RECORD = {"type": "document", "id": "a", "title": "Doc a", "text": "info a"}
NUMBER = {"type": "calculation", "expression": "3*7", "value": 21.0}


def add(memory, action):
    memory.update(action, TOOLS.execute(action))


def populate(names, capacity=4):
    memory = WorkingMemory(capacity)
    for name in names:
        add(memory, ToolCall("read_document", {"document_id": name}))
    return memory


def test_document_content():
    assert populate("a").retrieve() == [RECORD]


def test_document_snapshot_is_independent():
    memory = WorkingMemory()
    obs = TOOLS.execute(READ)
    memory.update(READ, obs)
    assert obs == TOOLS.execute(READ)
    obs["data"]["text"] = "changed"
    copy = memory.retrieve()
    assert copy == [RECORD]
    copy[0]["text"] = "changed"
    assert memory.retrieve() == [RECORD]


def test_expression_and_value():
    memory = WorkingMemory()
    add(memory, CALC)
    assert memory.retrieve() == [NUMBER]


def test_different_expressions_are_separate():
    memory = WorkingMemory()
    add(memory, CALC)
    add(memory, ToolCall("calculate", {"expression": "7*3"}))
    assert memory.retrieve() == [NUMBER, dict(NUMBER, expression="7*3")]


def test_search_does_not_use_capacity():
    memory = populate("a", 1)
    add(memory, ToolCall("search", {"query": "Doc", "top_k": 1}))
    assert memory.retrieve() == [RECORD]


def test_failed_calls_are_not_stored():
    memory = WorkingMemory()
    add(memory, ToolCall("read_document", {"document_id": "missing"}))
    add(memory, ToolCall("calculate", {"expression": "1/0"}))
    assert memory.retrieve() == []


def test_document_update_keeps_position():
    memory = populate("ab")
    obs = TOOLS.execute(READ)
    obs["data"]["text"] = "revised"
    memory.update(READ, obs)
    rows = memory.retrieve()
    assert [row["id"] for row in rows] == ["a", "b"]
    assert rows[0]["text"] == "revised"


def test_duplicated_calculations_use_one_slot():
    memory = WorkingMemory()
    add(memory, CALC)
    add(memory, READ)
    add(memory, CALC)
    assert memory.retrieve() == [NUMBER, RECORD]


def test_fifo_not_lru():
    memory = populate("abcacd", capacity=3)
    assert [row["id"] for row in memory.retrieve()] == ["b", "c", "d"]


def test_shared_capacity_across_record_types():
    memory = populate("a", 1)
    add(memory, CALC)
    assert memory.retrieve() == [NUMBER]


def test_empty_message():
    assert WorkingMemory().build_message() is None


def test_memory_is_user_data():
    memory = populate("a")
    add(memory, CALC)
    expected = MEMORY_PREFIX + json.dumps([RECORD, NUMBER], ensure_ascii=False, sort_keys=True)
    assert memory.build_message() == {"role": "user", "content": expected}
    assert memory.retrieve() == [RECORD, NUMBER]


def test_recall_after_trimming():
    model = QueueModel([call(document_id="a"), call("calculate", expression="3*7"), final("21")])
    run = Agent(model, TOOLS, history_mode="last", memory_capacity=2).run("first")
    assert run.status == "completed" and len(model.calls) == 3
    assert [len(x) for x in model.calls] == [2, 5, 5]
    assert model.calls[2][:2] == run.messages[:2] and model.calls[2][3:] == run.messages[4:6]
    expected = MEMORY_PREFIX + json.dumps([RECORD, NUMBER], sort_keys=True)
    assert model.calls[2][2] == {"role": "user", "content": expected}
    assert len(run.messages) == 7
    assert not any(m["content"].startswith(MEMORY_PREFIX) for m in run.messages)


def test_capacity_and_no_leaks_between_questions():
    model = QueueModel([call(document_id="a"), call(document_id="b"), final(), final()])
    student = Agent(model, TOOLS, memory_capacity=1)
    student.run("first")
    student.run("second")
    assert len(model.calls[2]) == 7
    rows = json.loads(model.calls[2][2]["content"].removeprefix(MEMORY_PREFIX))
    assert [row["id"] for row in rows] == ["b"]
    assert len(model.calls[3]) == 2 and "info b" not in str(model.calls[3])


def test_no_memory_for_errors_or_search():
    model = QueueModel([call("search", query="Doc", top_k=1), "oops", call(document_id="missing"),
                        call(document_id="a"), final()])
    run = Agent(model, TOOLS, history_mode="last", memory_capacity=2).run("q")
    assert run.status == "completed" and [len(m) for m in model.calls] == [2, 4, 4, 4, 5]
    assert model.calls[-1][2]["content"] == MEMORY_PREFIX + json.dumps([RECORD], sort_keys=True)
