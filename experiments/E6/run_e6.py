import json
import os
import subprocess
import sys
import time
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]
TRAIN_SCRIPT = SCRIPT_DIR / "train_ablation_structural.py"

DATA_DIR = ROOT_DIR / "output" / "semantic_dataset"
RUNS_DIR = DATA_DIR / "runs"
LOG_DIR = RUNS_DIR / "E6_launcher_logs"

FEATURE_MODES = ("none", "depth", "root")
SEEDS = (42, 7, 21)


# ============================================================
# Launcher
# ============================================================

def main():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Training script not found: {TRAIN_SCRIPT}"
        )

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment": "E6_structural_features",
        "feature_modes": list(FEATURE_MODES),
        "seeds": list(SEEDS),
        "experiments": [],
        "successful": 0,
        "skipped": 0,
        "failed": 0,
        "total_seconds": 0.0,
    }

    batch_start = time.time()

    total_runs = len(FEATURE_MODES) * len(SEEDS)
    run_number = 0

    for feature_mode in FEATURE_MODES:
        for seed in SEEDS:
            run_number += 1

            run_name = f"E6_{feature_mode}_seed{seed}"
            run_dir = RUNS_DIR / run_name
            report_path = run_dir / "training_report.json"
            log_path = LOG_DIR / f"{run_name}.log"

            print()
            print("=" * 72)
            print(f"[{run_number}/{total_runs}] {run_name}")
            print("=" * 72)

            if report_path.exists():
                print(f"SKIP: report already exists: {report_path}")

                summary["experiments"].append({
                    "feature_mode": feature_mode,
                    "seed": seed,
                    "status": "SKIPPED_REPORT_EXISTS",
                    "report": str(report_path.relative_to(ROOT_DIR)),
                })
                summary["skipped"] += 1
                continue

            env = os.environ.copy()
            env["E6_FEATURE_MODE"] = feature_mode
            env["E6_SEED"] = str(seed)

            start = time.time()

            try:
                with log_path.open(
                    "w",
                    encoding="utf-8",
                ) as log_file:
                    process = subprocess.run(
                        [sys.executable, str(TRAIN_SCRIPT)],
                        cwd=ROOT_DIR,
                        env=env,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )

                elapsed = time.time() - start

                if process.returncode == 0 and report_path.exists():
                    status = "SUCCESS"
                    summary["successful"] += 1
                    print(f"SUCCESS: {run_name} ({elapsed / 60:.1f} min)")
                else:
                    status = "FAILED"
                    summary["failed"] += 1
                    print(
                        f"FAILED: {run_name}; "
                        f"return code={process.returncode}"
                    )
                    print(f"See log: {log_path}")

                summary["experiments"].append({
                    "feature_mode": feature_mode,
                    "seed": seed,
                    "status": status,
                    "return_code": process.returncode,
                    "elapsed_seconds": round(elapsed, 2),
                    "report": (
                        str(report_path.relative_to(ROOT_DIR))
                        if report_path.exists()
                        else None
                    ),
                    "log": str(log_path.relative_to(ROOT_DIR)),
                })

            except Exception as exc:
                elapsed = time.time() - start
                summary["failed"] += 1

                summary["experiments"].append({
                    "feature_mode": feature_mode,
                    "seed": seed,
                    "status": "FAILED_EXCEPTION",
                    "error": repr(exc),
                    "elapsed_seconds": round(elapsed, 2),
                    "log": str(log_path.relative_to(ROOT_DIR)),
                })

                print(f"FAILED: {run_name}: {exc}")

    summary["total_seconds"] = round(
        time.time() - batch_start,
        2,
    )

    summary_path = LOG_DIR / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 72)
    print("E6 BATCH SUMMARY")
    print("=" * 72)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSummary saved to: {summary_path}")

    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
