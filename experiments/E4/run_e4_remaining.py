
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime


# ============================================================
# Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]

TRAIN_SCRIPT = SCRIPT_DIR / "train_ablation_depth.py"

RUNS_DIR = (
    PROJECT_DIR
    / "output"
    / "semantic_dataset"
    / "runs"
)

LOG_DIR = RUNS_DIR / "E4_launcher_logs"

# The E4-L2 seed42 experiment has already been completed.
EXPERIMENTS = [
    (1, 42),
    (1, 7),
    (1, 21),

    (2, 7),
    (2, 21),

    (3, 42),
    (3, 7),
    (3, 21),
]

SKIP_EXISTING_REPORTS = True


# ============================================================
# Helpers
# ============================================================

def get_run_dir(depth, seed):
    return RUNS_DIR / f"E4_depth{depth}_seed{seed}"


def get_report_path(depth, seed):
    return get_run_dir(depth, seed) / "training_report.json"


def get_log_path(depth, seed):
    return LOG_DIR / f"E4_depth{depth}_seed{seed}.log"


def run_experiment(depth, seed, index, total):

    run_name = f"E4-L{depth}, seed={seed}"

    report_path = get_report_path(depth, seed)
    log_path = get_log_path(depth, seed)

    print("\n" + "=" * 70)
    print(f"EXPERIMENT {index}/{total}: {run_name}")
    print("=" * 70)

    # Avoid accidentally overwriting completed experiments.
    if SKIP_EXISTING_REPORTS and report_path.exists():
        print(f"SKIPPED: report already exists: {report_path}")
        return "SKIPPED"

    env = os.environ.copy()
    env["E4_DEPTH"] = str(depth)
    env["E4_SEED"] = str(seed)

    command = [
        sys.executable,
        "-u",
        str(TRAIN_SCRIPT),
    ]

    start_time = datetime.now()

    print(f"Started: {start_time:%Y-%m-%d %H:%M:%S}")
    print(f"Log: {log_path}")
    print()

    log_path.parent.mkdir(parents=True, exist_ok=True)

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

            # Stream output to both console and log file.
            assert process.stdout is not None

            for line in process.stdout:
                print(line, end="")
                log_file.write(line)

            return_code = process.wait()

        elapsed = datetime.now() - start_time

        if return_code == 0 and report_path.exists():
            print(f"\nCOMPLETED: {run_name}")
            print(f"Duration: {elapsed}")
            print(f"Report: {report_path}")
            return "SUCCESS"

        print(f"\nFAILED: {run_name}")
        print(f"Exit code: {return_code}")
        print(f"Duration: {elapsed}")
        print(f"Check log: {log_path}")

        return "FAILED"

    except Exception as error:
        print(f"\nLAUNCH ERROR: {run_name}")
        print(repr(error))
        return "FAILED"


# ============================================================
# Main
# ============================================================

def main():

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Training script not found: {TRAIN_SCRIPT}"
        )

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    total = len(EXPERIMENTS)
    results = []

    overall_start = datetime.now()

    print("=" * 70)
    print("E4 DEPTH ABLATION — BATCH RUNNER")
    print("=" * 70)
    print(f"Experiments: {total}")
    print(f"Python: {sys.executable}")
    print(f"Training script: {TRAIN_SCRIPT}")
    print(f"Logs: {LOG_DIR}")
    print()
    print("Planned experiments:")

    for depth, seed in EXPERIMENTS:
        print(f"  E4-L{depth}, seed={seed}")

    print()
    print("Starting sequential execution...")

    for index, (depth, seed) in enumerate(EXPERIMENTS, start=1):

        status = run_experiment(
            depth=depth,
            seed=seed,
            index=index,
            total=total,
        )

        results.append({
            "depth": depth,
            "seed": seed,
            "status": status,
        })

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    elapsed = datetime.now() - overall_start

    print("\n" + "=" * 70)
    print("E4 BATCH RUN SUMMARY")
    print("=" * 70)

    for result in results:
        print(
            f"E4-L{result['depth']}, "
            f"seed={result['seed']}: "
            f"{result['status']}"
        )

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

    print("-" * 70)
    print(f"Successful: {successful}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")
    print(f"Total time: {elapsed}")
    print("=" * 70)

    # Save machine-readable summary.
    import json

    summary_path = LOG_DIR / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "experiments": results,
                "successful": successful,
                "skipped": skipped,
                "failed": failed,
                "total_seconds": elapsed.total_seconds(),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSummary saved to: {summary_path}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
