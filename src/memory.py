"""Working memory for a single question."""

from copy import deepcopy
import json

from .protocol import ToolCall

MEMORY_PREFIX = "WORKING_MEMORY\n"


class WorkingMemory:
    def __init__(self, capacity: int = 4):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.items: dict[tuple[str, str], dict] = {}

    def update(self, action: ToolCall, observation: dict) -> None:
        """Store successful reads and calculations in insertion order."""

        if observation.get("kind") != "tool_result" or observation.get("ok") is not True:
            return
        if action.tool == "read_document":
            data = observation["data"]
            key = ("document", data["id"])
            record = {"type": "document", **{k: data[k] for k in ("id", "title", "text")}}
        elif action.tool == "calculate":
            expression = action.arguments["expression"]
            key = ("calculation", expression)
            record = {"type": "calculation", "expression": expression,
                      "value": observation["data"]["value"]}
        else:
            return
        self.items[key] = deepcopy(record)
        if len(self.items) > self.capacity:
            del self.items[next(iter(self.items))]

    def retrieve(self) -> list[dict]:
        """Return copies of the records, oldest first."""

        return deepcopy(list(self.items.values()))

    def build_message(self) -> dict[str, str] | None:
        """Format the records as a user message, or return None if empty."""

        if not self.items:
            return None
        content = json.dumps(self.retrieve(), ensure_ascii=False, sort_keys=True)
        return {"role": "user", "content": MEMORY_PREFIX + content}
