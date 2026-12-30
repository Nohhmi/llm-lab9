"""Conversation history and agent execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Protocol

from .memory import WorkingMemory
from .protocol import FinalAnswer, OBSERVATION_PREFIX, SYSTEM_PROMPT, parse_action


class Model(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


@dataclass
class Step:
    index: int
    raw: str
    observation: dict | None


@dataclass
class RunResult:
    question: str
    status: str
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None
    model_calls: int = 0


def build_initial_messages(question: str, descriptions: list[dict]) -> list[dict[str, str]]:
    """Build the system and user messages for a new question."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonblank string")
    tools = json.dumps(descriptions, ensure_ascii=False, sort_keys=True)
    return [{"role": "system", "content": SYSTEM_PROMPT + tools},
            {"role": "user", "content": question}]


def append_turn(messages: list[dict], raw: str, observation: dict | None) -> list[dict]:
    """Return a copy of the history with the response and optional observation."""

    history = deepcopy(messages)
    history.append({"role": "assistant", "content": raw})
    if observation is not None:
        data = json.dumps(observation, ensure_ascii=False, sort_keys=True)
        history.append({"role": "user", "content": OBSERVATION_PREFIX + data})
    return history


def select_history(messages: list[dict], mode: str) -> list[dict]:
    """Return a separate copy of the context selected by full or last."""

    if mode == "full":
        return deepcopy(messages)
    if mode != "last":
        raise ValueError("invalid history mode")
    start = max((i for i in range(2, len(messages))
                 if messages[i]["role"] == "assistant"), default=len(messages))
    return deepcopy(messages[:2] + messages[start:])


class Agent:
    def __init__(self, model: Model, registry, max_steps: int = 8, history_mode: str = "full",
                 memory_capacity: int | None = None):
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if history_mode not in {"full", "last"}:
            raise ValueError("invalid history mode")
        self.memory_capacity = memory_capacity
        self.model, self.registry = model, registry
        self.max_steps, self.history_mode = max_steps, history_mode

    def run(self, question: str) -> RunResult:
        """Run up to max_steps model calls and record the full interaction."""

        history = build_initial_messages(question, self.registry.descriptions())
        result = RunResult(question, "step_limit", messages=history)
        memory = WorkingMemory(self.memory_capacity) if self.memory_capacity is not None else None
        for index in range(1, self.max_steps + 1):
            context = select_history(result.messages, self.history_mode)
            if memory is not None and (message := memory.build_message()):
                context.insert(2, message)
            result.model_calls += 1
            try:
                raw = self.model.complete(context)
                if not isinstance(raw, str):
                    raise TypeError("model response must be a string")
            except Exception as exc:
                result.status = "model_error"
                result.error = str(exc)
                break

            try:
                action = parse_action(raw)
            except ValueError as exc:
                observation = {"kind": "protocol_error",
                               "error": {"code": "invalid_action", "message": str(exc)}}
            else:
                if isinstance(action, FinalAnswer):
                    result.status = "completed"
                    result.answer = action.answer
                    result.citations = list(action.citations)
                    observation = None
                else:
                    observation = self.registry.execute(action)
                    if memory is not None:
                        memory.update(action, observation)
            result.steps.append(Step(index, raw, observation))
            result.messages = append_turn(result.messages, raw, observation)
            if result.status == "completed":
                break
        return result
