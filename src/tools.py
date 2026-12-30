"""Document search, retrieval and arithmetic tools."""

from __future__ import annotations

import ast
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path
import re
from typing import Any

STOP_WORDS = frozenset({"a", "an", "the", "is", "are", "of", "for", "to", "in", "and"})


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]
    handler: Callable[..., Any]


def _tokens(text):
    return set(word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS)


def search_documents(documents: list[Document], query: str, top_k: int) -> list[dict]:
    """Rank documents by keyword overlap, breaking ties by document ID."""
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("query must contain 1..200 nonblank characters")
    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("top_k must be an integer in 1..5")
    hits = []
    for document in documents:
        score = len(_tokens(query) & _tokens(document.title + " " + document.text))
        if score:
            hits.append({"id": document.id, "title": document.title, "score": score,
                         "snippet": document.text[:140]})
    return sorted(hits, key=lambda row: (-row["score"], row["id"]))[:top_k]


def read_document(documents: list[Document], document_id: str) -> dict[str, str]:
    """Return the ID, title and full text of a document."""
    for document in documents:
        if document.id == document_id:
            return {"id": document.id, "title": document.title, "text": document.text}
    raise ValueError("unknown document ID")


def calculate(expression: str) -> dict[str, float]:
    """Evaluate an arithmetic expression with parentheses and the four basic operators."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 200:
        raise ValueError("expression must contain 1..200 characters")
    tree = ast.parse(expression.strip(), mode="eval")
    if len(list(ast.walk(tree))) > 64:
        raise ValueError("expression is too complex")
    binary = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            value = binary[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            value = unary[type(node.op)](visit(node.operand))
        else:
            raise ValueError("only numbers, +, -, *, /, and parentheses are allowed")
        if not math.isfinite(value) or abs(value) > 1e12:
            raise ValueError("arithmetic value is outside the allowed range")
        return value

    return {"value": float(visit(tree.body))}


def _validate(arguments, parameters):
    if not isinstance(arguments, dict) or set(arguments) != set(parameters):
        raise ValueError("argument names must exactly match the tool schema")
    for name, kind in parameters.items():
        value = arguments[name]
        if not ((kind == "string" and isinstance(value, str))
                or (kind == "integer" and type(value) is int)):
            raise ValueError(f"argument {name} must have type {kind}")


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec):
        if not spec.name or spec.name in self._tools:
            raise ValueError("tool names must be nonempty and unique")
        if any(kind not in {"string", "integer"} for kind in spec.parameters.values()):
            raise ValueError("unsupported parameter type")
        self._tools[spec.name] = spec

    def descriptions(self):
        return [{"name": spec.name, "description": spec.description,
                 "parameters": deepcopy(spec.parameters)}
                for _, spec in sorted(self._tools.items())]

    def execute(self, call):
        """Return a tool_result containing data or an error."""
        def failure(code, message):
            return {"kind": "tool_result", "tool": call.tool, "ok": False,
                    "error": {"code": code, "message": message}}
        if call.tool not in self._tools:
            return failure("unknown_tool", "tool is not registered; inspect the available tool list")
        spec = self._tools[call.tool]
        try:
            _validate(call.arguments, spec.parameters)
        except ValueError as exc:
            return failure("invalid_arguments", str(exc))
        try:
            data = spec.handler(**deepcopy(call.arguments))
            json.dumps(data, allow_nan=False)
        except Exception as exc:
            return failure("execution_error", str(exc))
        return {"kind": "tool_result", "tool": call.tool, "ok": True, "data": data}


def load_documents(path: str | Path) -> list[Document]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    documents = [Document(**row) for row in rows]
    if not documents or any(not all(isinstance(value, str) and value.strip()
                                   for value in (doc.id, doc.title, doc.text)) for doc in documents):
        raise ValueError("documents require nonblank id/title/text")
    if len({doc.id for doc in documents}) != len(documents):
        raise ValueError("document IDs must be unique")
    return documents


def build_registry(documents: list[Document]) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec("search", "Search English keywords. query: 1..200 chars; top_k: 1..5.",
                              {"query": "string", "top_k": "integer"},
                              lambda query, top_k: search_documents(documents, query, top_k)))
    registry.register(ToolSpec("read_document", "Read full evidence for a known document ID.",
                              {"document_id": "string"},
                              lambda document_id: read_document(documents, document_id)))
    registry.register(ToolSpec("calculate", "Bounded arithmetic using numbers, +,-,*,/,parentheses.",
                              {"expression": "string"}, calculate))
    return registry
