"""Answer, citation and execution metrics."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
import re
import unicodedata

from .agent import RunResult

NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?")


@dataclass(frozen=True)
class Task:
    id: str
    answers: tuple[str, ...]
    source_sets: tuple[tuple[str, ...], ...]
    tolerance: str = "0"


def normalize_answer(answer: str) -> str:
    """Normalize case, spacing and answers that consist of a single number."""
    text = " ".join(unicodedata.normalize("NFKC", answer).casefold().split())
    if NUMBER_PATTERN.fullmatch(text):
        try:
            return str(Decimal(text).normalize())
        except InvalidOperation:
            pass
    return text


def _matches(answer: str | None, task: Task) -> bool:
    """Compare against aliases and task-specific numeric tolerance."""
    if answer is None:
        return False
    actual = normalize_answer(answer)
    for expected in task.answers:
        expected = normalize_answer(expected)
        if actual == expected:
            return True
        try:
            a, b = Decimal(actual), Decimal(expected)
            if a.is_finite() and b.is_finite() and abs(a - b) <= Decimal(task.tolerance):
                return True
        except DecimalException:
            pass
    return False


def score_run(result: RunResult, task: Task) -> dict:
    """Check the short answer and whether the cited documents were actually read."""
    observations = [step.observation for step in result.steps if step.observation]
    tools = [obs for obs in observations if obs["kind"] == "tool_result"]
    read_ids = {obs["data"]["id"] for obs in tools
                if obs["tool"] == "read_document" and obs["ok"]}
    completed = result.status == "completed"
    answer_correct = bool(completed and _matches(result.answer, task))
    cited = set(result.citations)
    covers_sources = any(set(group) <= cited if group else not cited for group in task.source_sets)
    citation_correct = (completed and len(cited) == len(result.citations)
                        and covers_sources and cited <= read_ids)
    success = answer_correct and citation_correct
    return {"completed": completed, "answer_correct": answer_correct,
            "citation_correct": citation_correct, "success": success, "status": result.status,
            "steps": len(result.steps), "model_calls": result.model_calls,
            "tool_calls": len(tools), "tool_errors": sum(not obs["ok"] for obs in tools),
            "protocol_errors": sum(obs["kind"] == "protocol_error" for obs in observations)}


def summarize_scores(scores: list[dict]) -> dict:
    """Keep all scheduled questions, including unfinished and unattempted runs."""
    if not scores:
        raise ValueError("scores must not be empty")
    count = len(scores)
    calls = sum(row["tool_calls"] for row in scores)
    steps = sum(row["steps"] for row in scores)
    return {"count": count, "completion_rate": sum(row["completed"] for row in scores) / count,
            "answer_accuracy": sum(row["answer_correct"] for row in scores) / count,
            "citation_accuracy": sum(row["citation_correct"] for row in scores) / count,
            "success_rate": sum(row["success"] for row in scores) / count,
            "mean_steps": steps / count,
            "mean_model_calls": sum(row["model_calls"] for row in scores) / count,
            "mean_tool_calls": calls / count,
            "tool_error_rate": sum(row["tool_errors"] for row in scores) / calls if calls else None,
            "protocol_error_rate": sum(row["protocol_errors"] for row in scores) / steps if steps else 0.0,
            "model_error_rate": sum(row["status"] == "model_error" for row in scores) / count,
            "step_limit_rate": sum(row["status"] == "step_limit" for row in scores) / count}
