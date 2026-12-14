"""Compare the DPPBench adapters on the Adult split and metric used in Table 2."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
OPENML_ID = 45068
TASK = "adult_paper"
EXPECTED_SHAPE = (48842, 14)


def load_adult(cache_dir):
    dataset = fetch_openml(data_id=OPENML_ID, as_frame=True, data_home=cache_dir)
    features = dataset.data.copy()
    if features.shape != EXPECTED_SHAPE or "income" in features:
        raise ValueError(f"Unexpected Adult OpenML schema: {features.shape}, {list(features)}")
    labels = dataset.target.astype(str).str.strip().str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError(f"Unexpected Adult OpenML labels: {dataset.target.unique()}")
    for column in features.select_dtypes(include=["category"]).columns:
        features[column] = features[column].astype(object)
    return features.assign(income=labels.astype("int64"))


def prepare_split(frame, seed_root, seed):
    # The public artifact splits the full OpenML row order without stratification.
    pool, test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=seed)
    train, val = train_test_split(pool, test_size=0.2, random_state=seed)
    task_root = seed_root / TASK
    (task_root / "data").mkdir(parents=True)
    frozen = task_root / "std_test"
    frozen.mkdir()
    frame.iloc[pool].to_parquet(frozen / "train_frozen.parquet", index=False)
    frame.iloc[test].to_parquet(frozen / "std_test.parquet", index=False)
    partitions = {"train": train, "validation": val, "test": test}
    meta = {
        "task": TASK, "source_openml_id": OPENML_ID, "seed": seed,
        "split_method": "random_holdout", "test_size": 0.2, "validation_fraction_of_pool": 0.2,
        "train_frozen_rows": len(pool), "std_test_rows": len(test), "target_col": "income",
        "partitions": {
            name: {"rows": len(indices), "row_positions_sha256": hashlib.sha256(
                np.asarray(indices, dtype="<i8").tobytes()).hexdigest()}
            for name, indices in partitions.items()
        },
    }
    (frozen / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"seed={seed} train={len(train)} val={len(val)} test={len(test)}", flush=True)
    return len(test)


def evaluate(args, baseline, seed, seed_root, test_rows):
    output = seed_root / "results"
    output.mkdir(exist_ok=True)
    command = [
        sys.executable, "-u", "scripts/evaluate_baseline.py", "--baseline", baseline,
        "--data_names", TASK, "--data_dir", str(seed_root), "--skip_build", "--model", "MLP",
        "--seed", str(seed), "--gpu_id", str(args.gpu_id), "--small_n", str(args.small_n),
        "--output_dir", str(output),
    ]
    if baseline == "CtxPipe":
        command += ["--training_mode", "scratch", "--ctxpipe_gte_model_path", args.ctxpipe_encoder,
                    "--context_cache_dir", str(args.data_dir / "ctxpipe_context_cache")]
    log_path = output / f"{baseline}.log"
    print(f"seed={seed} {baseline} log={log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    csv_path = output / baseline / "results.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream), {})
    error = row.get("error") or row.get("baseline_eval_error") or row.get("std_test_error")
    score = float(row.get("std_test_metric") or "nan")
    if error or row.get("std_test_metric_name") != "macro_f1" or not math.isfinite(score):
        raise ValueError(f"{error or 'missing finite macro-F1'} ({csv_path})")
    if row.get("std_test_n_rows") != str(test_rows):
        raise ValueError(f"Expected {test_rows} scored test rows ({csv_path})")
    return 100 * score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/mnt/sdb/jiaqinyi/dataset/adult"),
                        help="Cache directory for OpenML downloads.")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--baselines", choices=("DAGPipe", "CtxPipe"), nargs="+", default=["DAGPipe", "CtxPipe"])
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--small-n", type=int, default=0,
                        help="Optional search sample limit for smoke tests; 0 uses all train/validation rows.")
    parser.add_argument("--ctxpipe-encoder", default=os.environ.get("CTXPIPE_GTE_MODEL_PATH") or
                        "/mnt/sdb/dengjiale/dppbench/llm_ckpt/Qwen3-8B")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("seeds must be distinct and within the NumPy random seed range")
    if len(set(args.baselines)) != len(args.baselines) or args.small_n < 0:
        parser.error("baselines must be distinct and --small-n must be nonnegative")
    args.data_dir = args.data_dir.resolve()
    output = (args.output_root or Path("/mnt/sdb/jiaqinyi/dppbench/output/adult") /
              f"{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}").resolve()
    frame = load_adult(args.data_dir)
    output.mkdir(parents=True)
    print(f"output={output}", flush=True)
    seed_runs = []
    for seed in args.seeds:
        seed_root = output / f"seed_{seed}"
        seed_runs.append((seed, seed_root, prepare_split(frame, seed_root, seed)))
    if args.prepare_only:
        return 0

    failed = False
    with (output / "macro_f1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["baseline", "seed", "macro_f1_x100", "error"])
        for baseline in args.baselines:
            scores = []
            for seed, seed_root, test_rows in seed_runs:
                try:
                    score = evaluate(args, baseline, seed, seed_root, test_rows)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    writer.writerow([baseline, seed, "", str(error)])
                    print(f"{baseline} seed={seed}: {error}", flush=True)
                    failed = True
                else:
                    writer.writerow([baseline, seed, f"{score:.8f}", ""])
                    scores.append(score)
                    print(f"{baseline} seed={seed}: macro-F1 ×100 = {score:.2f}", flush=True)
                stream.flush()
            if len(scores) == len(seed_runs) and len(scores) >= 2:
                print(f"{baseline}: {statistics.mean(scores):.2f} ± {statistics.stdev(scores):.2f}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
