"""Question and answer loading."""

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re

from .evaluation import Task


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    category: str


def load_questions(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [Question(**row) for row in rows]
    if not questions or any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", q.id)
                            or not q.question.strip() or not q.category.strip() for q in questions):
        raise ValueError("questions need safe unique IDs and nonblank question/category")
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("question IDs must be unique")
    return questions


def load_answer_key(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for row in rows:
        task = Task(row["id"], tuple(row["answers"]), tuple(tuple(g) for g in row["source_sets"]),
                    str(row.get("tolerance", "0")))
        if (task.id in result or not task.answers or not task.source_sets
                or any(not isinstance(a, str) or not a.strip() for a in task.answers)
                or any(len(set(group)) != len(group) or any(not isinstance(x, str) or not x.strip() for x in group)
                       for group in task.source_sets)
                or not Decimal(task.tolerance).is_finite() or Decimal(task.tolerance) < 0):
            raise ValueError("invalid answer key")
        result[task.id] = task
    return result
