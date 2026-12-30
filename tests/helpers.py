"""Simulated model and sample responses."""

from copy import deepcopy
import json


def call(tool="read_document", **arguments):
    return json.dumps({"type": "tool_call", "tool": tool, "arguments": arguments})


def final(answer="13", citations=()):
    return json.dumps({"type": "final", "answer": answer, "citations": list(citations)})


class QueueModel:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages):
        self.calls.append(deepcopy(messages))
        if not self.responses:
            raise RuntimeError("test response queue exhausted")
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value
