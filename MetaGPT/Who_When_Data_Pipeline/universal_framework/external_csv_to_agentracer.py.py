#!/usr/bin/env python3
"""Convert external trajectory CSV/TSV files into AgenTracer task files.

Input columns (required):
- question
- prediction
- expected_output
- score
- cost

Output files:
- success_tasks_with_logs.json (for attacker)
- failed_tasks_with_logs.json (for diagnose)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


REQUIRED_COLUMNS = {"question", "prediction", "expected_output", "score", "cost"}


def detect_dialect(file_path: Path) -> csv.Dialect:
    sample = file_path.read_text(encoding="utf-8", errors="ignore")[:8192]
    if not sample.strip():
        raise ValueError(f"Input file is empty: {file_path}")

    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        return csv.get_dialect("excel")


def parse_score(raw_score: str) -> float:
    raw = (raw_score or "").strip().lower()
    if raw in {"true", "pass", "correct", "yes"}:
        return 1.0
    if raw in {"false", "fail", "wrong", "no"}:
        return 0.0

    try:
        return float(raw_score)
    except (TypeError, ValueError):
        return 0.0


def normalize_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def read_rows(file_path: Path) -> List[Dict[str, str]]:
    dialect = detect_dialect(file_path)
    rows: List[Dict[str, str]] = []

    with file_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        if not reader.fieldnames:
            raise ValueError("No header found in input file.")

        fieldnames = [normalize_text(name) for name in reader.fieldnames]
        missing = REQUIRED_COLUMNS - set(fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        for raw in reader:
            row = {k.strip(): normalize_text(v) for k, v in raw.items() if k}
            rows.append(row)

    return rows


def build_log_data(task_id: str, row: Dict[str, str], score: float) -> Dict[str, Any]:
    prediction = row["prediction"]

    return {
        "task_id": task_id,
        "question_ID": task_id,
        "question": row["question"],
        "ground_truth": row["expected_output"],
        "model_prediction": prediction,
        "score": score,
        "cost": row.get("cost", ""),
        "history": [
            {
                "step": 0,
                "role": "assistant",
                "name": "ExternalAgent",
                "content": prediction,
            }
        ],
        "system_prompts": {
            "ExternalAgent": (
                "Answer the question directly. This trajectory was imported from an "
                "external agent run."
            )
        },
        "source": "external_csv",
    }


def split_tasks(
    rows: Iterable[Dict[str, str]],
    task_prefix: str,
    pass_threshold: float,
    dedupe: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    success_tasks: List[Dict[str, Any]] = []
    failed_tasks: List[Dict[str, Any]] = []
    seen = set()
    deduped_count = 0

    for idx, row in enumerate(rows, start=1):
        question = normalize_text(row.get("question"))
        prediction = normalize_text(row.get("prediction"))
        expected = normalize_text(row.get("expected_output"))

        if dedupe:
            key = (question, prediction, expected)
            if key in seen:
                deduped_count += 1
                continue
            seen.add(key)

        task_id = f"{task_prefix}_{idx:06d}"
        score = parse_score(row.get("score", ""))
        log_data = build_log_data(task_id, row, score)

        if score >= pass_threshold:
            success_tasks.append(
                {
                    "task_id": task_id,
                    "success_info": {
                        "status": "pass",
                        "source": "external_csv",
                    },
                    "log_data": log_data,
                }
            )
        else:
            failed_tasks.append(
                {
                    "task_id": task_id,
                    "failure_info": {
                        "status": "fail",
                        "source": "external_csv",
                    },
                    "log_data": log_data,
                }
            )

    return success_tasks, failed_tasks, deduped_count


def write_json(data: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert external trajectory CSV/TSV to AgenTracer task files for "
            "attacker/diagnose processors."
        )
    )
    parser.add_argument("--input", required=True, help="Path to CSV/TSV file")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory (writes success_tasks_with_logs.json and failed_tasks_with_logs.json)",
    )
    parser.add_argument(
        "--task-prefix",
        default="external",
        help="Task ID prefix (default: external)",
    )
    parser.add_argument(
        "--pass-threshold",
        type=float,
        default=1.0,
        help="Rows with score >= threshold are treated as success (default: 1.0)",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Keep duplicate rows (default behavior removes exact duplicates by question/prediction/expected_output).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    rows = read_rows(input_path)
    success_tasks, failed_tasks, deduped_count = split_tasks(
        rows,
        task_prefix=args.task_prefix,
        pass_threshold=args.pass_threshold,
        dedupe=not args.no_dedupe,
    )

    success_file = output_dir / "success_tasks_with_logs.json"
    failed_file = output_dir / "failed_tasks_with_logs.json"
    summary_file = output_dir / "external_conversion_summary.json"

    write_json(success_tasks, success_file)
    write_json(failed_tasks, failed_file)

    summary = {
        "input_file": str(input_path),
        "output_dir": str(output_dir),
        "total_rows": len(rows),
        "deduplicated_rows": deduped_count,
        "success_tasks": len(success_tasks),
        "failed_tasks": len(failed_tasks),
        "pass_threshold": args.pass_threshold,
        "task_prefix": args.task_prefix,
    }
    write_json(summary, summary_file)

    print("Conversion complete:")
    print(f"- success tasks: {len(success_tasks)} -> {success_file}")
    print(f"- failed tasks:  {len(failed_tasks)} -> {failed_file}")
    print(f"- deduplicated rows: {deduped_count}")
    print(f"- summary: {summary_file}")


if __name__ == "__main__":
    main()
