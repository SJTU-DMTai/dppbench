"""Compare DeepPrep action stopping and repetition recovery using the same native-chain prompt."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("home_credit", "default_credit", "amazon_beauty")
VARIANTS = {
    "control": (),
    "stopping": ("--deepprep_action_stopping",),
    "repetition": ("--deepprep_repetition_recovery",),
    "combined": ("--deepprep_action_stopping", "--deepprep_repetition_recovery"),
}
FORMAT_ERROR = re.compile(
    r"invalid_action_syntax:|incomplete_action:|numbered_or_bulleted_chain:|"
    r"multiple_actions:|missing_plan:|Operator parse/validation failed:"
)


def summarize(run_dir: Path) -> dict:
    result_file = run_dir / "results.csv"
    result = {}
    if result_file.exists():
        with result_file.open(encoding="utf-8", newline="") as handle:
            result = next(csv.DictReader(handle), {})
    artifact = next(run_dir.glob("DeepPrep/*/agent_log.json"), None)
    agent = json.loads(artifact.read_text(encoding="utf-8")) if artifact else {}
    archive_path = artifact.with_name("candidate_archive.json") if artifact else None
    archive = {}
    if archive_path and archive_path.exists():
        archive = json.loads(archive_path.read_text(encoding="utf-8"))["summary"]
    scores = [
        candidate for candidate in agent.get("candidate_scores", [])
        if candidate.get("evaluated")
        and isinstance(candidate.get("fitness"), (float, int))
        and math.isfinite(candidate["fitness"])
    ]
    feedback = [
        item["content"] for item in agent.get("transcript", [])
        if item["role"] == "environment"
    ]
    turns = agent.get("n_turns")
    return {
        "status": "ok" if result and not result.get("error") and scores else "error",
        "error": result.get("error") or ("" if scores else "No scored candidate; see run.log"),
        "turns": turns,
        "format_error_turns": sum(bool(FORMAT_ERROR.search(item)) for item in feedback) if artifact else None,
        "duplicate_feedback_turns": sum("\nDUPLICATE:" in item for item in feedback) if artifact else None,
        "unique_scored_candidates": len(scores) if artifact else None,
        "at_least_two_scored": int(len(scores) >= 2) if artifact else None,
        "candidates_with_input_fingerprints": archive.get("candidates_with_input_fingerprints"),
        "distinct_model_inputs": archive.get("distinct_model_inputs"),
        "branch_switches": archive.get("branch_switches"),
        "feedback_resets": agent.get("repeated_feedback_resets"),
        "metric": scores[0]["metric_name"] if scores else None,
        "first_fitness": scores[0]["fitness"] if scores else None,
        "best_fitness": max(item["fitness"] for item in scores) if scores else None,
        "fitness_gain": max(item["fitness"] for item in scores) - scores[0]["fitness"] if scores else None,
        "selected_ops": "|".join(agent.get("ops", [])),
        "termination_reason": agent.get("termination_reason"),
        "search_seconds": result.get("baseline_search_inference_seconds"),
        "artifact": str(artifact) if artifact else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-memory-mb", type=float, default=71680)
    parser.add_argument("--max-gpu-memory-mb", type=float, default=81920)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct values")
    output = args.output_dir.resolve()
    if not args.dry_run:
        if not args.data_dir.is_dir() or not args.checkpoint.is_dir():
            parser.error("--data-dir and --checkpoint must be existing directories")
        output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "summary.csv"
    experiment_env = {**os.environ, "DPPBENCH_SEARCH_ARCHIVE": "1"}
    failed = False
    for seed in args.seeds:
        for task in TASKS:
            for variant, flags in VARIANTS.items():
                run_dir = output / f"seed{seed}" / task / variant
                command = [
                    sys.executable, "-u", "scripts/evaluate_baseline.py",
                    "--baseline", "DeepPrep", "--data_names", task,
                    "--data_dir", str(args.data_dir.resolve()),
                    "--deepprep_model_path", str(args.checkpoint.resolve()),
                    "--output_dir", str(run_dir),
                    "--output_csv", str(run_dir / "results.csv"),
                    "--gpu_id", str(args.gpu_id), "--seed", str(seed),
                    "--max_llm_calls", "10", "--max_pipeline_len", "10",
                    "--max_memory_mb", str(args.max_memory_mb),
                    "--max_gpu_memory_mb", str(args.max_gpu_memory_mb),
                    "--shared_repair", "--skip_build", "--deepprep_search_only", *flags,
                ]
                if args.dry_run:
                    print(shlex.join(command))
                    continue
                run_dir.mkdir(parents=True)
                print(f"seed={seed} task={task} variant={variant}", flush=True)
                with (run_dir / "run.log").open("w", encoding="utf-8") as log:
                    log.write(shlex.join(command) + "\n")
                    log.flush()
                    process = subprocess.run(
                        command, cwd=ROOT, env=experiment_env, stdout=log, stderr=subprocess.STDOUT
                    )
                row = {"seed": seed, "task": task, "variant": variant, **summarize(run_dir)}
                if process.returncode:
                    row.update(status="error", error=f"Exit {process.returncode}: {row['error']}")
                failed |= row["status"] != "ok"
                new_summary = not summary_path.exists()
                with summary_path.open("a", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if new_summary:
                        writer.writeheader()
                    writer.writerow(row)
    if not args.dry_run:
        print(f"Summary written to {summary_path}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
