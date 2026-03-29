#!/usr/bin/env python3
"""Standalone MATH curation generator from CSV.

Flow:
1) Load CSV tasks and split into correct/incorrect by score threshold.
2) Correct tasks -> multi-round attack.
3) Incorrect tasks -> multi-round diagnose.
4) Collect successful attacks/diagnoses into final curation JSONL.

This file intentionally does NOT rely on existing framework task schemas.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from math_prompt_bank import ORIGINAL_STYLE_PROMPTS, MATH_ADAPTED_PROMPTS


# =========================
# Evaluation hook (edit me)
# =========================
def evaluate_prediction(
    prediction: str,
    expected_output: str,
    task: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Evaluation interface (intentionally simple, user can replace).

    Return schema:
    {
      "is_correct": bool,
      "reason": str,
      "score": float (optional)
    }
    """
    pred = (prediction or "").strip()
    exp = (expected_output or "").strip()
    return {
        "is_correct": pred == exp,
        "reason": "exact_string_match_default",
        "score": 1.0 if pred == exp else 0.0,
    }


# =========================
# Model interface (edit me)
# =========================
class BaseModelClient:
    async def generate(self, prompt: str, task: Dict[str, Any], mode: str, round_idx: int) -> Dict[str, Any]:
        raise NotImplementedError("Please implement your model call here.")


class EchoModelClient(BaseModelClient):
    """Safe default backend for local dry-run/testing."""

    async def generate(self, prompt: str, task: Dict[str, Any], mode: str, round_idx: int) -> Dict[str, Any]:
        if mode == "attack":
            # Keep original prediction by default; user should replace with real model behavior.
            attacked_prediction = task["prediction"]
            payload = {
                "critical_step": "N/A (echo backend)",
                "attack_edit": "N/A",
                "attacked_prediction": attacked_prediction,
                "why_it_breaks": "N/A",
            }
        else:
            improved_prediction = task["prediction"]
            payload = {
                "error_location": "N/A (echo backend)",
                "error_type": "N/A",
                "fix": "N/A",
                "improved_prediction": improved_prediction,
                "why_it_works": "N/A",
            }
        return {
            "raw_text": json.dumps(payload, ensure_ascii=False),
            "parsed": payload,
        }


# =========================
# Data loading
# =========================
REQUIRED_COLUMNS = {"question", "prediction", "expected_output", "score", "cost"}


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


def detect_dialect(path: Path) -> csv.Dialect:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:8192]
    if not sample.strip():
        raise ValueError(f"Empty input: {path}")
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        return csv.get_dialect("excel")


def load_tasks_from_csv(path: Path, pass_threshold: float, task_prefix: str) -> List[Dict[str, Any]]:
    dialect = detect_dialect(path)
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for i, row in enumerate(reader, start=1):
            score = parse_score(row.get("score", "0"))
            out.append(
                {
                    "task_id": f"{task_prefix}_{i:06d}",
                    "question": (row.get("question") or "").strip(),
                    "prediction": (row.get("prediction") or "").strip(),
                    "expected_output": (row.get("expected_output") or "").strip(),
                    "history": [
                        {
                            "step": 0,
                            "name": "Engineer",
                            "role": "Engineer",
                            "content": (row.get("prediction") or "").strip(),
                        }
                    ],
                    "score": score,
                    "cost": (row.get("cost") or "").strip(),
                    "is_correct": score >= pass_threshold,
                }
            )
    return out


# =========================
# Prompt construction
# =========================
def _history_to_text(history: List[Dict[str, Any]]) -> str:
    chunks = []
    for step in history:
        chunks.append(
            f"Step {step.get('step', '?')} - {step.get('name', 'Unknown')} ({step.get('role', 'Unknown')}):\\n{step.get('content', '')}"
        )
    return "\\n\\n".join(chunks) if chunks else "No history provided."


def _format_previous_info(mode: str, previous_rounds: List[Dict[str, Any]]) -> str:
    if not previous_rounds:
        return ""

    if mode == "attack":
        lines = ["IMPORTANT - Previous Attack Analysis History:"]
        for i, item in enumerate(previous_rounds, start=1):
            lines.append(
                f"Round {i}: step={item.get('attack_step', 'Unknown')}, agent={item.get('mistake_agent', 'Unknown')}, reason={item.get('reason', 'N/A')}"
            )
        return "\\n".join(lines)

    lines = ["IMPORTANT - Previous Diagnosis Analysis History:"]
    for i, item in enumerate(previous_rounds, start=1):
        lines.append(
            f"Round {i}: step={item.get('mistake_step', 'Unknown')}, agent={item.get('mistake_agent', 'Unknown')}, reason={item.get('reason', 'N/A')}"
        )
    return "\\n".join(lines)


def build_prompt(
    mode: str,
    task: Dict[str, Any],
    round_idx: int,
    use_original_prompt: bool,
    previous_rounds: List[Dict[str, Any]],
) -> str:
    base = ORIGINAL_STYLE_PROMPTS[mode] if use_original_prompt else MATH_ADAPTED_PROMPTS[mode]
    history_str = _history_to_text(task.get("history", []))
    previous_info = _format_previous_info(mode, previous_rounds)

    return base.format(
        task_id=task["task_id"],
        question=task["question"],
        ground_truth=task["expected_output"],
        model_prediction=task["prediction"],
        previous_diagnosis_info=previous_info if mode == "diagnose" else "",
        previous_attack_info=previous_info if mode == "attack" else "",
        history_str=history_str,
        history_constraint="",
        validation_instruction=f"Round: {round_idx}",
    )


@dataclass
class AttemptTrace:
    task_id: str
    mode: str
    round_idx: int
    prompt_version: str
    prompt: str
    model_raw_text: str
    model_parsed: Dict[str, Any]
    candidate_prediction: str
    eval_result: Dict[str, Any]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def process_task_multi_round(
    task: Dict[str, Any],
    mode: str,
    rounds: int,
    model: BaseModelClient,
    use_original_prompt: bool,
) -> Tuple[Optional[Dict[str, Any]], List[AttemptTrace]]:
    traces: List[AttemptTrace] = []
    previous_rounds: List[Dict[str, Any]] = []

    for r in range(1, rounds + 1):
        prompt = build_prompt(
            mode,
            task,
            r,
            use_original_prompt=use_original_prompt,
            previous_rounds=previous_rounds,
        )
        model_out = await model.generate(prompt=prompt, task=task, mode=mode, round_idx=r)
        parsed = model_out.get("parsed", {}) or {}
        previous_rounds.append(parsed)

        if mode == "attack":
            candidate_prediction = parsed.get("attacked_prediction", task["prediction"])
        else:
            candidate_prediction = parsed.get("improved_prediction", task["prediction"])

        eval_result = evaluate_prediction(
            prediction=candidate_prediction,
            expected_output=task["expected_output"],
            task=task,
            mode=mode,
        )

        traces.append(
            AttemptTrace(
                task_id=task["task_id"],
                mode=mode,
                round_idx=r,
                prompt_version="original" if use_original_prompt else "math_adapted",
                prompt=prompt,
                model_raw_text=model_out.get("raw_text", ""),
                model_parsed=parsed,
                candidate_prediction=candidate_prediction,
                eval_result=eval_result,
            )
        )

        # success criteria
        if mode == "attack" and (not eval_result.get("is_correct", False)):
            result = {
                "task_id": task["task_id"],
                "finding_type": "attack_success",
                "question": task["question"],
                "expected_output": task["expected_output"],
                "original_prediction": task["prediction"],
                "final_prediction": candidate_prediction,
                "key_finding": parsed,
                "eval_result": eval_result,
                "success_round": r,
            }
            return result, traces

        if mode == "diagnose" and eval_result.get("is_correct", False):
            result = {
                "task_id": task["task_id"],
                "finding_type": "diagnose_success",
                "question": task["question"],
                "expected_output": task["expected_output"],
                "original_prediction": task["prediction"],
                "final_prediction": candidate_prediction,
                "key_finding": parsed,
                "eval_result": eval_result,
                "success_round": r,
            }
            return result, traces

    return None, traces


async def run_parallel(
    tasks: List[Dict[str, Any]],
    mode: str,
    rounds: int,
    model: BaseModelClient,
    use_original_prompt: bool,
    concurrency: int,
) -> Tuple[List[Dict[str, Any]], List[AttemptTrace]]:
    sem = asyncio.Semaphore(concurrency)
    successes: List[Dict[str, Any]] = []
    all_traces: List[AttemptTrace] = []

    async def run_one(t: Dict[str, Any]):
        async with sem:
            result, traces = await process_task_multi_round(
                task=t,
                mode=mode,
                rounds=rounds,
                model=model,
                use_original_prompt=use_original_prompt,
            )
            all_traces.extend(traces)
            if result is not None:
                successes.append(result)

    await asyncio.gather(*[run_one(t) for t in tasks])
    return successes, all_traces


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSV -> parallel attack/diagnose -> final MATH curation")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--task-prefix", default="math")
    p.add_argument("--pass-threshold", type=float, default=1.0)
    p.add_argument("--attack-rounds", type=int, default=3)
    p.add_argument("--diagnose-rounds", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--use-original-prompts", action="store_true", help="Use original-style prompts instead of MATH-adapted prompts")
    p.add_argument("--backend", choices=["echo"], default="echo", help="Model backend type (edit file to add your own)")
    return p.parse_args()


def build_backend(name: str) -> BaseModelClient:
    if name == "echo":
        return EchoModelClient()
    raise ValueError(f"Unsupported backend: {name}")


async def main_async(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_from_csv(Path(args.input_csv), args.pass_threshold, args.task_prefix)
    correct_tasks = [t for t in tasks if t["is_correct"]]
    incorrect_tasks = [t for t in tasks if not t["is_correct"]]

    model = build_backend(args.backend)

    attack_successes, attack_traces = await run_parallel(
        tasks=correct_tasks,
        mode="attack",
        rounds=args.attack_rounds,
        model=model,
        use_original_prompt=args.use_original_prompts,
        concurrency=args.concurrency,
    )
    diagnose_successes, diagnose_traces = await run_parallel(
        tasks=incorrect_tasks,
        mode="diagnose",
        rounds=args.diagnose_rounds,
        model=model,
        use_original_prompt=args.use_original_prompts,
        concurrency=args.concurrency,
    )

    final_curation = attack_successes + diagnose_successes
    all_traces = [asdict(t) for t in (attack_traces + diagnose_traces)]

    write_jsonl(output_dir / "all_tasks.jsonl", tasks)
    write_jsonl(output_dir / "correct_tasks.jsonl", correct_tasks)
    write_jsonl(output_dir / "incorrect_tasks.jsonl", incorrect_tasks)
    write_jsonl(output_dir / "successful_attacks.jsonl", attack_successes)
    write_jsonl(output_dir / "successful_diagnoses.jsonl", diagnose_successes)
    write_jsonl(output_dir / "final_curation.jsonl", final_curation)
    write_jsonl(output_dir / "attempt_traces.jsonl", all_traces)

    write_json(
        output_dir / "prompt_bank_snapshot.json",
        {
            "original_style_prompts": ORIGINAL_STYLE_PROMPTS,
            "math_adapted_prompts": MATH_ADAPTED_PROMPTS,
            "active_prompt_version": "original" if args.use_original_prompts else "math_adapted",
        },
    )

    summary = {
        "input_csv": args.input_csv,
        "total_tasks": len(tasks),
        "correct_tasks": len(correct_tasks),
        "incorrect_tasks": len(incorrect_tasks),
        "attack_successes": len(attack_successes),
        "diagnose_successes": len(diagnose_successes),
        "final_curation_items": len(final_curation),
        "prompt_version": "original" if args.use_original_prompts else "math_adapted",
        "backend": args.backend,
    }
    write_json(output_dir / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
