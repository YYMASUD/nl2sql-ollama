"""Execution-accuracy evaluation for nl2sql-ollama.

Usage:
    python eval/run_eval.py --models qwen2.5-coder:7b llama3.1:8b
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.db import make_engine  # noqa: E402
from app.executor import ExecutionError, QueryExecutor  # noqa: E402
from app.pipeline import NL2SQLPipeline  # noqa: E402

_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load and validate the question bank."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("questions.json must contain a list")
    return payload


def normalize_cell(value: Any) -> Any:
    """Normalise a cell so numeric formatting differences do not matter."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal):
        return round(float(value), 2)
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value.strip()
    return value


def rows_match(
    predicted: Sequence[Sequence[Any]],
    gold: Sequence[Sequence[Any]],
    *,
    ordered: bool,
) -> bool:
    """Compare result sets, preserving order only when the gold SQL orders."""
    predicted_norm = [tuple(normalize_cell(cell) for cell in row) for row in predicted]
    gold_norm = [tuple(normalize_cell(cell) for cell in row) for row in gold]
    if not ordered:
        return Counter(predicted_norm) == Counter(gold_norm)
    return predicted_norm == gold_norm


def execute_gold(
    settings: Settings, questions: list[dict[str, Any]]
) -> dict[int, list[list[Any]] | None]:
    """Execute every gold query once and cache its result set."""
    engine = make_engine(
        settings.db_url,
        read_only=True,
        timeout_seconds=max(settings.query_timeout_seconds, 30),
    )
    executor = QueryExecutor(
        engine,
        timeout_seconds=max(settings.query_timeout_seconds, 30),
        max_rows=10_000,
    )
    gold: dict[int, list[list[Any]] | None] = {}
    for item in questions:
        sql = item.get("sql")
        if not sql:
            gold[item["id"]] = None
            continue
        try:
            gold[item["id"]] = executor.execute(sql).rows
        except ExecutionError as exc:
            print(f"  ! gold SQL failed for question {item['id']}: {exc}", file=sys.stderr)
            gold[item["id"]] = None
    engine.dispose()
    return gold


def evaluate_model(
    model: str,
    questions: list[dict[str, Any]],
    gold: dict[int, list[list[Any]] | None],
    base_settings: Settings,
    *,
    verbose: bool,
) -> dict[str, Any]:
    """Run one model over all questions and return aggregate metrics."""
    settings = base_settings.model_copy(
        update={"llm_model": model, "max_rows": max(base_settings.max_rows, 1000)}
    )
    pipeline = NL2SQLPipeline(settings=settings)
    results: list[dict[str, Any]] = []

    for index, item in enumerate(questions, start=1):
        started = time.perf_counter()
        correct = False
        error: str | None = None
        attempts = 0
        sql: str | None = None
        answerable: bool | None = None
        try:
            response = pipeline.ask(item["question"])
            attempts = int(response.get("attempts") or 0)
            sql = response.get("sql")
            answerable = bool(response.get("answerable", True))
            if item.get("answerable", True):
                correct = rows_match(
                    response.get("rows") or [],
                    gold.get(item["id"]) or [],
                    ordered=bool(_ORDER_BY_RE.search(item.get("sql") or "")),
                )
            else:
                correct = answerable is False
        except Exception as exc:  # noqa: BLE001 - evaluation must keep going
            error = str(exc)

        latency_ms = (time.perf_counter() - started) * 1000
        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "correct": correct,
                "attempts": attempts,
                "latency_ms": round(latency_ms, 1),
                "answerable": answerable,
                "sql": sql,
                "error": error,
            }
        )
        if verbose:
            marker = "PASS" if correct else "FAIL"
            print(f"  [{index:02d}/{len(questions)}] {marker}  {item['question']}")
        else:
            print(f"  [{index:02d}/{len(questions)}] {item['question']}", file=sys.stderr)

    accuracy = 100.0 * sum(1 for r in results if r["correct"]) / max(len(results), 1)
    attempts_values = [r["attempts"] for r in results if r["attempts"]]
    latencies = [r["latency_ms"] for r in results]
    pipeline.engine.dispose()
    return {
        "accuracy": round(accuracy, 1),
        "avg_attempts": round(statistics.fmean(attempts_values), 2) if attempts_values else 0.0,
        "avg_latency_ms": round(statistics.fmean(latencies), 1) if latencies else 0.0,
        "correct": sum(1 for r in results if r["correct"]),
        "total": len(results),
        "questions": results,
    }


def print_table(summary: dict[str, dict[str, Any]]) -> None:
    """Print a compact model comparison table."""
    header = f"{'model':<32}{'accuracy':>10}{'avg attempts':>15}{'avg latency':>14}"
    print()
    print(header)
    print("-" * len(header))
    for model, data in summary.items():
        print(
            f"{model:<32}{data['accuracy']:>9.1f}%"
            f"{data['avg_attempts']:>15.2f}{data['avg_latency_ms']:>12.0f} ms"
        )
    print()


def main() -> int:
    """CLI entry point."""
    defaults = get_settings()
    parser = argparse.ArgumentParser(description="Run NL2SQL execution-accuracy evaluation")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[defaults.llm_model],
        help="Ollama model names to compare",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).with_name("questions.json"),
        help="Path to the question bank",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("results.json"),
        help="Where to write detailed results",
    )
    parser.add_argument("--db-url", default=defaults.db_url, help="Database URL override")
    parser.add_argument("--only", nargs="*", type=int, help="Only run these question ids")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions")
    parser.add_argument("--quiet", action="store_true", help="Only print the summary table")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.only:
        selected = set(args.only)
        questions = [item for item in questions if item["id"] in selected]
    if args.limit > 0:
        questions = questions[: args.limit]

    settings = defaults.model_copy(update={"db_url": args.db_url})
    print(f"Evaluating {len(questions)} question(s) against {args.db_url}")
    if "postgres" in args.db_url.lower():
        print(
            "Warning: questions.json gold SQL targets SQLite (strftime); "
            "PostgreSQL gold execution may fail.",
            file=sys.stderr,
        )
    print("Executing gold SQL...")
    gold = execute_gold(settings, questions)

    summary: dict[str, dict[str, Any]] = {}
    for model in args.models:
        print(f"\nModel: {model}")
        started = time.perf_counter()
        try:
            summary[model] = evaluate_model(
                model, questions, gold, settings, verbose=not args.quiet
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  ! model failed: {exc}", file=sys.stderr)
            summary[model] = {
                "accuracy": 0.0,
                "avg_attempts": 0.0,
                "avg_latency_ms": 0.0,
                "correct": 0,
                "total": len(questions),
                "questions": [],
                "error": str(exc),
            }
        print(f"  finished in {time.perf_counter() - started:.1f}s")

    print_table(summary)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "db_url": args.db_url,
        "questions": len(questions),
        "models": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Detailed results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
