"""Run the full 12-run training-sample-size experiment sequentially.

Each run is an isolated subprocess so that a failure cannot corrupt the
results of runs that already finished. A run is considered complete when its
metrics JSON and checkpoint both exist; completed runs are skipped on restart.

Usage:
    python experiments/sample_size/run_sample_size.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from sample_size_common import (  # noqa: E402
    CONFIG_PATH,
    build_subset_manifest,
    load_config,
    load_manifest,
    output_root,
    project_path,
    size_specs,
    write_json_atomic,
)

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_sample_size.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output directory (used by smoke tests).",
    )
    return parser.parse_args(argv)


def prepare_manifest(config: dict, root: Path) -> dict:
    manifest_path = root / "subsets" / "subset_manifest.json"
    data_dir = project_path(config["data"]["data_dir"])

    print("Loading training split once to build the fixed nested subsets...")
    train_data = torch.load(
        data_dir / "train.pt", map_location="cpu", weights_only=False
    )
    try:
        fresh = build_subset_manifest(train_data, config)
    finally:
        del train_data
        gc.collect()

    existing = load_manifest(manifest_path)
    if existing is not None:
        if existing.get("order_sha256") != fresh["order_sha256"]:
            raise RuntimeError(
                "Existing subset manifest does not match the deterministic order "
                "derived from train.pt. Refusing to mix incompatible subsets. "
                f"Existing: {existing.get('order_sha256')}; fresh: {fresh['order_sha256']}."
            )
        if existing.get("subset_order_seed") != fresh["subset_order_seed"]:
            raise RuntimeError("Existing subset manifest has a different order seed.")
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(manifest_path, fresh)

    snapshot = {
        "experiment": config["experiment"],
        "config_source": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
        "subset_order_seed": fresh["subset_order_seed"],
        "total_characters": fresh["total_characters"],
        "total_graphs": fresh["total_graphs"],
        "order_sha256": fresh["order_sha256"],
        "sizes": fresh["sizes"],
        "training_seeds": config["training_seeds"],
        "training": config["training"],
        "data": config["data"],
    }
    write_json_atomic(root / "config.json", snapshot)

    print("Fixed nested subsets:")
    for entry in fresh["sizes"]:
        print(
            f"  {entry['label']:>4}: "
            f"{entry['actual_characters']:>5} characters, "
            f"{entry['train_graphs']:>5} graphs"
        )
    print(f"Subset order SHA-256: {fresh['order_sha256']}")
    return fresh


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def tail(path: Path, line_count: int = 80) -> str:
    if not path.exists():
        return ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as file:
            lines = file.readlines()
        return "".join(lines[-line_count:])
    except Exception as exc:
        return f"<could not read log: {exc!r}>"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))
    root = output_root(config, args.output_root)

    for directory in ("checkpoints", "logs", "metrics", "plots", "subsets"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / "logs" / "failures").mkdir(parents=True, exist_ok=True)

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Training script not found: {TRAIN_SCRIPT}")

    manifest = prepare_manifest(config, root)

    size_specs_list = size_specs(config)
    seeds = list(config["training_seeds"])
    total_runs = len(size_specs_list) * len(seeds)
    run_number = 0
    batch_start = time.time()

    summary = {
        "experiment": "sample_size",
        "subset_order_seed": config["subset_order_seed"],
        "order_sha256": manifest["order_sha256"],
        "total_characters": manifest["total_characters"],
        "sizes": manifest["sizes"],
        "seeds": seeds,
        "experiments": [],
        "successful": 0,
        "skipped": 0,
        "failed": 0,
        "total_seconds": 0.0,
    }
    summary_path = root / "logs" / "batch_summary.json"

    for spec in size_specs_list:
        for seed in seeds:
            run_number += 1
            label = spec["label"]
            run_name = f"{label}_seed{seed}"
            metrics_path = root / "metrics" / f"{run_name}.json"
            checkpoint_path = root / "checkpoints" / f"{run_name}_best_model.pt"
            log_path = root / "logs" / f"{run_name}.log"
            failure_path = root / "logs" / "failures" / f"{run_name}.json"

            print()
            print("=" * 72)
            print(f"[{run_number}/{total_runs}] {run_name}")
            print("=" * 72)

            if metrics_path.exists() and checkpoint_path.exists():
                metrics = read_json(metrics_path) or {}
                print(f"SKIP: completed run already on disk: {metrics_path}")
                summary["experiments"].append(
                    {
                        "size_label": label,
                        "seed": seed,
                        "status": "SKIPPED_COMPLETED",
                        "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
                        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                        "macro_f1": metrics.get("macro_f1"),
                        "test_loss": metrics.get("test_loss"),
                    }
                )
                summary["skipped"] += 1
                write_json_atomic(summary_path, summary)
                continue

            force = metrics_path.exists() and not checkpoint_path.exists()
            command = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--size-label",
                label,
                "--seed",
                str(seed),
                "--config",
                str(Path(args.config)),
                "--output-root",
                str(root),
            ]
            if force:
                command.append("--force")

            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            environment["PYTHONIOENCODING"] = "utf-8"

            start = time.time()
            try:
                with log_path.open("w", encoding="utf-8") as log_file:
                    process = subprocess.run(
                        command,
                        cwd=PROJECT_ROOT,
                        env=environment,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                elapsed = time.time() - start

                metrics = read_json(metrics_path)
                if process.returncode == 0 and metrics is not None and checkpoint_path.exists():
                    status = "SUCCESS"
                    summary["successful"] += 1
                    print(f"SUCCESS: {run_name} ({elapsed / 60:.1f} min)")
                    summary["experiments"].append(
                        {
                            "size_label": label,
                            "seed": seed,
                            "status": status,
                            "return_code": process.returncode,
                            "elapsed_seconds": round(elapsed, 2),
                            "actual_train_characters": metrics.get(
                                "actual_train_characters"
                            ),
                            "train_graphs": metrics.get("train_graphs"),
                            "macro_f1": metrics.get("macro_f1"),
                            "micro_f1": metrics.get("micro_f1"),
                            "test_loss": metrics.get("test_loss"),
                            "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
                            "checkpoint": str(
                                checkpoint_path.relative_to(PROJECT_ROOT)
                            ),
                            "log": str(log_path.relative_to(PROJECT_ROOT)),
                        }
                    )
                else:
                    status = "FAILED"
                    summary["failed"] += 1
                    diagnostic = {
                        "size_label": label,
                        "seed": seed,
                        "status": status,
                        "return_code": process.returncode,
                        "elapsed_seconds": round(elapsed, 2),
                        "metrics_exists": metrics_path.exists(),
                        "checkpoint_exists": checkpoint_path.exists(),
                        "log": str(log_path.relative_to(PROJECT_ROOT)),
                        "log_tail": tail(log_path),
                        "command": command,
                    }
                    write_json_atomic(failure_path, diagnostic)
                    summary["experiments"].append(
                        {
                            "size_label": label,
                            "seed": seed,
                            "status": status,
                            "return_code": process.returncode,
                            "elapsed_seconds": round(elapsed, 2),
                            "failure_diagnostics": str(
                                failure_path.relative_to(PROJECT_ROOT)
                            ),
                            "log": str(log_path.relative_to(PROJECT_ROOT)),
                        }
                    )
                    print(
                        f"FAILED: {run_name}; return code={process.returncode}. "
                        f"See {log_path} and {failure_path}"
                    )
            except Exception as exc:
                elapsed = time.time() - start
                summary["failed"] += 1
                diagnostic = {
                    "size_label": label,
                    "seed": seed,
                    "status": "FAILED_EXCEPTION",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": round(elapsed, 2),
                    "log": str(log_path.relative_to(PROJECT_ROOT)),
                    "log_tail": tail(log_path),
                    "command": command,
                }
                write_json_atomic(failure_path, diagnostic)
                summary["experiments"].append(
                    {
                        "size_label": label,
                        "seed": seed,
                        "status": "FAILED_EXCEPTION",
                        "error": repr(exc),
                        "elapsed_seconds": round(elapsed, 2),
                        "failure_diagnostics": str(
                            failure_path.relative_to(PROJECT_ROOT)
                        ),
                    }
                )
                print(f"FAILED: {run_name}: {exc}")

            summary["total_seconds"] = round(time.time() - batch_start, 2)
            write_json_atomic(summary_path, summary)

    summary["total_seconds"] = round(time.time() - batch_start, 2)
    write_json_atomic(summary_path, summary)

    print()
    print("=" * 72)
    print("SAMPLE-SIZE BATCH SUMMARY")
    print("=" * 72)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "successful",
                    "skipped",
                    "failed",
                    "total_seconds",
                )
            },
            indent=2,
        )
    )
    print(f"Summary saved to: {summary_path}")

    if summary["failed"] > 0:
        print("Some runs failed. Completed runs were preserved; rerun to retry.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
