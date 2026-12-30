"""Run the agent and save execution traces."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from src.agent import Agent, RunResult
from src.backends import APIConfig, APIError, APIModel, summarize_requests
from src.data import load_answer_key, load_questions
from src.evaluation import score_run, summarize_scores
from src.tools import build_registry, load_documents

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_trace(result, path):
    lines = [f"# {result.question}", "", f"Status: {result.status}",
             f"Answer: {result.answer}", f"Citations: {', '.join(result.citations)}",
             f"Model calls: {result.model_calls}", ""]
    for step in result.steps:
        lines.extend([f"## Step {step.index}", "", "Model response:", "```text", step.raw, "```", ""])
        if step.observation is not None:
            lines.extend(["Actual environment observation:", "```json",
                          json.dumps(step.observation, ensure_ascii=False, indent=2), "```", ""])
    if result.error:
        lines.append(f"Error: {result.error}")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Lab 9: real-LLM tool-using agent")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--check", action="store_true", help="One real API connection/JSON probe")
    target.add_argument("--suite", action="store_true", help="Run all questions in the selected dataset")
    target.add_argument("--task", help="Run one question ID")
    parser.add_argument("--max-requests", type=int, default=64, help="Total HTTP attempts, including retries, across this process")
    parser.add_argument("--max-retries", type=int, default=1, help="Extra HTTP attempts per logical call")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--token-field", choices=["max_tokens", "max_completion_tokens"])
    parser.add_argument("--temperature", type=float, default=None, help="Omitted if not supplied")
    parser.add_argument("--json-mode", action="store_true", help="Only for APIs supporting response_format=json_object")
    parser.add_argument("--model", help="Overrides LLM_MODEL")
    parser.add_argument("--base-url", help="Overrides LLM_BASE_URL; API root including version path")
    parser.add_argument("--out-dir", type=Path, help="New or empty directory (default: outputs/<run>)")
    args = parser.parse_args()
    if args.max_requests <= 0 or args.max_retries < 0:
        parser.error("request budget must be positive and retries nonnegative")
    if args.out_dir is None:
        name = "check" if args.check else "suite" if args.suite else "task"
        args.out_dir = Path("outputs") / name
        index = 1
        while args.out_dir.exists():
            index += 1
            args.out_dir = Path("outputs") / f"{name}-{index}"
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error("output directory must be new or empty; refusing to overwrite a run")
    return args, parser


def main():
    args, parser = parse_args()
    try:
        config = APIConfig.from_env(base_url=args.base_url, model=args.model, timeout=args.timeout,
                                    max_output_tokens=args.max_output_tokens, token_field=args.token_field,
                                    temperature=args.temperature, json_mode=args.json_mode,
                                    max_retries=args.max_retries, max_requests=args.max_requests)
    except ValueError as exc:
        parser.error(str(exc))
    metadata = {"transport": "chat_completions_api", "mode": "check" if args.check else "agent",
                "api": config.public(), "python": sys.version.split()[0]}
    if not args.check:
        data = ROOT / "data"
        registry = build_registry(load_documents(data / "documents.json"))
        questions = load_questions(data / "questions.json")
        if args.task is not None:
            questions = [q for q in questions if q.id == args.task]
            if not questions:
                parser.error("unknown question ID")
        answer_key = load_answer_key(data / "answers.json")
        if any(q.id not in answer_key for q in questions):
            parser.error("answer key must cover every selected question")
        metadata.update(history="full", max_steps=8, memory_capacity=None,
                        dataset={name: hashlib.sha256((data / f"{name}.json").read_bytes()).hexdigest()
                                 for name in ("documents", "questions", "answers")})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    write_json(args.out_dir / "config.json", metadata)

    def save_request(row):
        with (args.out_dir / "requests.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    model = APIModel(config, on_record=save_request)
    if args.check:
        model.task_id = "connection-check"
        messages = [{"role": "system", "content": 'Reply with exactly this JSON object: {"ok":true}.'},
                    {"role": "user", "content": "Check the text JSON interface."}]
        try:
            text = model.complete(messages)
            try:
                valid = json.loads(text) == {"ok": True}
            except ValueError:
                valid = False
            result = {"api_connected": True, "json_probe_passed": valid, "response": text,
                      "transport": summarize_requests(model.records)}
        except (APIError, ValueError) as exc:
            result = {"api_connected": False, "json_probe_passed": False, "error": str(exc),
                      "transport": summarize_requests(model.records)}
        write_json(args.out_dir / "connection.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"saved connection check to {args.out_dir}")
        return 0 if result["api_connected"] and result["json_probe_passed"] else 2

    (args.out_dir / "traces").mkdir()
    stop_after_error = False
    for question in questions:
        model.task_id = question.id
        start = len(model.records)
        if stop_after_error:
            result = RunResult(question.question, "not_run", error="stopped after an API failure; fix service and start a new run")
        else:
            result = Agent(model, registry, max_steps=metadata["max_steps"], history_mode=metadata["history"]).run(question.question)
        if result.status == "model_error":
            stop_after_error = True
        score = score_run(result, answer_key[question.id])
        rows.append({"task_id": question.id, "category": question.category, "result": asdict(result),
                     "score": score, "transport": summarize_requests(model.records[start:])})
        write_trace(result, args.out_dir / "traces" / f"{question.id}.md")
        write_json(args.out_dir / "results.json", {"config": metadata, "runs": rows})
        print(f"{question.id:20} status={result.status:16} calls={result.model_calls} answer={result.answer}")
    scores = [row["score"] for row in rows]
    summary = {"config": metadata, "planned_tasks": len(questions), "recorded_tasks": len(rows),
               "attempted_tasks": sum(row["transport"]["http_requests"] > 0 for row in rows),
               "metrics": summarize_scores(scores),
               "transport": summarize_requests(model.records)}
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(f"saved config, per-task traces, results, summary and request metadata to {args.out_dir}")
    return 2 if stop_after_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
