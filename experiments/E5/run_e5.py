
import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]

TRAIN_SCRIPT = SCRIPT_DIR / "train_ablation_pooling.py"

RUNS_DIR = (
    PROJECT_DIR
    / "output"
    / "semantic_dataset"
    / "runs"
)

LOG_DIR = RUNS_DIR / "E5_launcher_logs"

SEEDS = [42, 7, 21]
AGGREGATIONS = ["sum", "concat"]


def run_experiment(aggregation, seed, index, total):

    run_name = f"E5_{aggregation}_seed{seed}"

    run_dir = RUNS_DIR / run_name
    report_path = run_dir / "training_report.json"
    log_path = LOG_DIR / f"{run_name}.log"

    print("\n" + "=" * 70)
    print(f"EXPERIMENT {index}/{total}: {run_name}")
    print("=" * 70)

    # Do not overwrite an experiment with an existing report.
    if report_path.exists():
        print(f"SKIPPED: {report_path}")
        return "SKIPPED"

    env = os.environ.copy()
    env["E5_AGGREGATION"] = aggregation
    env["E5_SEED"] = str(seed)

    command = [
        sys.executable,
        "-u",
        str(TRAIN_SCRIPT),
    ]

    start_time = datetime.now()

    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Started: {start_time:%Y-%m-%d %H:%M:%S}")
    print(f"Log: {log_path}")

    try:
        with log_path.open(
            "w",
            encoding="utf-8",
            buffering=1,
        ) as log_file:

            process = subprocess.Popen(
                command,
                cwd=PROJECT_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            assert process.stdout is not None

            for line in process.stdout:
                print(line, end="")
                log_file.write(line)

            return_code = process.wait()

        elapsed = datetime.now() - start_time

        if return_code == 0 and report_path.exists():
            print(f"\nCOMPLETED: {run_name}")
            print(f"Duration: {elapsed}")
            return "SUCCESS"

        print(f"\nFAILED: {run_name}")
        print(f"Exit code: {return_code}")
        print(f"Duration: {elapsed}")
        print(f"Log: {log_path}")

        return "FAILED"

    except Exception as error:
        print(f"\nLAUNCH ERROR: {run_name}")
        print(repr(error))
        return "FAILED"


def main():

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(TRAIN_SCRIPT)

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    experiments = [
        (aggregation, seed)
        for aggregation in AGGREGATIONS
        for seed in SEEDS
    ]

    results = []
    start = datetime.now()

    print("=" * 70)
    print("E5 POOLING ABLATION")
    print("=" * 70)

    for index, (aggregation, seed) in enumerate(
        experiments,
        start=1,
    ):
        status = run_experiment(
            aggregation,
            seed,
            index,
            len(experiments),
        )

        results.append({
            "aggregation": aggregation,
            "seed": seed,
            "status": status,
        })

    elapsed = datetime.now() - start

    successful = sum(
        item["status"] == "SUCCESS"
        for item in results
    )

    skipped = sum(
        item["status"] == "SKIPPED"
        for item in results
    )

    failed = sum(
        item["status"] == "FAILED"
        for item in results
    )

    summary = {
        "experiments": results,
        "successful": successful,
        "skipped": skipped,
        "failed": failed,
        "total_seconds": elapsed.total_seconds(),
    }

    summary_path = LOG_DIR / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("E5 SUMMARY")
    print("=" * 70)

    for item in results:
        print(
            f"{item['aggregation']} "
            f"seed={item['seed']}: {item['status']}"
        )

    print("-" * 70)
    print(f"Successful: {successful}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    print(f"Total time: {elapsed}")
    print(f"Summary: {summary_path}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
