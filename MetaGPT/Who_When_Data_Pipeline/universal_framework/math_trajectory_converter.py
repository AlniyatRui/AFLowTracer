#!/usr/bin/env python3
"""Direct CSV -> MATH task conversion (standalone, no dependency on existing framework formats)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

REQUIRED_COLUMNS = {"question", "prediction", "expected_output", "score", "cost"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert MATH trajectory CSV/TSV to lightweight task JSONL files")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--task-prefix", default="math")
    p.add_argument("--pass-threshold", type=float, default=1.0)
    p.add_argument("--keep-duplicates", action="store_true")
    return p.parse_args()


def detect_dialect(path: Path) -> csv.Dialect:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:8192]
    if not sample.strip():
        raise ValueError(f"Empty input: {path}")
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        return csv.get_dialect("excel")


def parse_score(value: str) -> float:
    x = (value or "").strip().lower()
    if x in {"pass", "true", "correct", "yes"}:
        return 1.0
    if x in {"fail", "false", "wrong", "no"}:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load_rows(path: Path) -> List[Dict[str, str]]:
    dialect = detect_dialect(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        out: List[Dict[str, str]] = []
        for row in reader:
            out.append({k: (v or "").strip() for k, v in row.items() if k})
        return out


def task_from_row(task_id: str, row: Dict[str, str], threshold: float) -> Dict[str, Any]:
    score = parse_score(row.get("score", "0"))
    return {
        "task_id": task_id,
        "question": row["question"],
        "prediction": row["prediction"],
        "expected_output": row["expected_output"],
        "score": score,
        "cost": row.get("cost", ""),
        "is_correct": score >= threshold,
        "source": "external_math_csv",
    }


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)

    rows = load_rows(input_csv)
    tasks: List[Dict[str, Any]] = []
    seen = set()
    removed = 0

    for i, row in enumerate(rows, start=1):
        t = task_from_row(f"{args.task_prefix}_{i:06d}", row, args.pass_threshold)
        if not args.keep_duplicates:
            key = (t["question"], t["prediction"], t["expected_output"])
            if key in seen:
                removed += 1
                continue
            seen.add(key)
        tasks.append(t)

    correct = [t for t in tasks if t["is_correct"]]
    incorrect = [t for t in tasks if not t["is_correct"]]

    write_jsonl(output_dir / "math_tasks.jsonl", tasks)
    write_jsonl(output_dir / "correct_tasks.jsonl", correct)
    write_jsonl(output_dir / "incorrect_tasks.jsonl", incorrect)

    summary = {
        "input_csv": str(input_csv),
        "total_rows": len(rows),
        "dedup_removed": removed,
        "total_tasks": len(tasks),
        "correct_tasks": len(correct),
        "incorrect_tasks": len(incorrect),
        "pass_threshold": args.pass_threshold,
    }
    write_json(output_dir / "conversion_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
