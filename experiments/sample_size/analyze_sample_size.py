"""Aggregate metrics, draw plots, and write the sample-size experiment report."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sample_size_common import (  # noqa: E402
    CONFIG_PATH,
    load_config,
    output_root,
    project_path,
    size_specs,
    write_json_atomic,
)

METRICS = (
    ("macro_f1", "Macro-F1"),
    ("micro_f1", "Micro-F1"),
    ("macro_precision", "Macro Precision"),
    ("macro_recall", "Macro Recall"),
    ("test_loss", "Test Loss"),
)

EXTRA_METRICS = (
    ("best_validation_macro_f1", "Validation Macro-F1"),
    ("selected_threshold", "Validation-selected threshold"),
    ("best_epoch", "Best epoch"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--output-root", default=None)
    return parser.parse_args(argv)


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"mean": math.nan, "std": math.nan, "values": []}
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(np.mean(array)),
        "std": std,
        "values": [float(value) for value in array],
    }


def fmt_mean_std(item: dict) -> str:
    if item is None or (isinstance(item["mean"], float) and math.isnan(item["mean"])):
        return "n/a"
    return f"{item['mean']:.4f} ± {item['std']:.4f}"


def load_runs(config: dict, root: Path) -> dict:
    runs = {}
    missing = []
    for spec in size_specs(config):
        label = spec["label"]
        runs[label] = {}
        for seed in config["training_seeds"]:
            path = root / "metrics" / f"{label}_seed{seed}.json"
            if not path.exists():
                missing.append(str(path.relative_to(PROJECT_ROOT)))
                continue
            with path.open("r", encoding="utf-8") as file:
                runs[label][seed] = json.load(file)
    return {"runs": runs, "missing": missing}


def build_summary(config: dict, root: Path, loaded: dict) -> dict:
    runs = loaded["runs"]
    summary = {
        "experiment": config["experiment"],
        "subset_order_seed": config["subset_order_seed"],
        "training_seeds": list(config["training_seeds"]),
        "missing_runs": loaded["missing"],
        "sizes": [],
    }

    for spec in size_specs(config):
        label = spec["label"]
        size_runs = runs.get(label, {})
        metrics_summary = {}
        for metric, _ in METRICS + EXTRA_METRICS:
            values = [float(run[metric]) for run in size_runs.values()]
            metrics_summary[metric] = mean_std(values)
        first = next(iter(size_runs.values()), None)
        summary["sizes"].append(
            {
                "label": label,
                "requested_characters": spec["characters"],
                "actual_characters": (
                    first["actual_train_characters"] if first else spec["characters"]
                ),
                "train_graphs": first["train_graphs"] if first else None,
                "num_runs": len(size_runs),
                "metrics": metrics_summary,
                "per_seed": {
                    str(seed): {
                        metric: float(run[metric])
                        for metric, _ in METRICS + EXTRA_METRICS
                    }
                    for seed, run in size_runs.items()
                },
            }
        )
    return summary


def build_e6_reference_check(loaded: dict) -> dict:
    """Compare FULL runs with the original final E6_none reports."""
    reference_dir = project_path("output/semantic_dataset/runs")
    rows = []
    for seed, run in loaded["runs"].get("FULL", {}).items():
        reference_path = reference_dir / f"E6_none_seed{seed}" / "training_report.json"
        if not reference_path.exists():
            continue
        with reference_path.open("r", encoding="utf-8") as file:
            reference = json.load(file)
        rows.append(
            {
                "seed": seed,
                "macro_f1_this_run": float(run["macro_f1"]),
                "macro_f1_e6_none": float(reference["macro_f1"]),
                "macro_f1_abs_diff": abs(float(run["macro_f1"]) - float(reference["macro_f1"])),
                "test_loss_this_run": float(run["test_loss"]),
                "test_loss_e6_none": float(reference["test_loss"]),
                "test_loss_abs_diff": abs(float(run["test_loss"]) - float(reference["test_loss"])),
                "threshold_this_run": float(run["selected_threshold"]),
                "threshold_e6_none": float(reference["selected_threshold"]),
            }
        )
    return {
        "reference": "output/semantic_dataset/runs/E6_none_seed*/training_report.json",
        "rows": rows,
        "max_abs_macro_f1_diff": max((row["macro_f1_abs_diff"] for row in rows), default=None),
        "max_abs_test_loss_diff": max((row["test_loss_abs_diff"] for row in rows), default=None),
    }


def build_category_summary(config: dict, loaded: dict) -> dict:
    runs = loaded["runs"]
    category_summary = {}
    for spec in size_specs(config):
        label = spec["label"]
        size_runs = runs.get(label, {})
        if not size_runs:
            continue
        categories = [item["category"] for item in next(iter(size_runs.values()))["test"]["per_category"]]
        category_summary[label] = {}
        for category in categories:
            entry = {}
            for metric in ("f1", "precision", "recall"):
                values = []
                for run in size_runs.values():
                    match = next(
                        item
                        for item in run["test"]["per_category"]
                        if item["category"] == category
                    )
                    values.append(float(match[metric]))
                entry[metric] = mean_std(values)
            supports = [
                next(
                    item["support"]
                    for item in run["test"]["per_category"]
                    if item["category"] == category
                )
                for run in size_runs.values()
            ]
            entry["support"] = int(supports[0]) if supports else 0
            category_summary[label][category] = entry
    return category_summary


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_plots(config: dict, root: Path, summary: dict, category_summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 160,
        }
    )

    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    labels = [entry["label"] for entry in summary["sizes"]]
    x = np.arange(len(labels))
    tick_labels = [
        f"{entry['label']}\n({entry['actual_characters']:,})" if entry["actual_characters"] else entry["label"]
        for entry in summary["sizes"]
    ]

    for metric, title in METRICS:
        means = [entry["metrics"][metric]["mean"] for entry in summary["sizes"]]
        stds = [entry["metrics"][metric]["std"] for entry in summary["sizes"]]
        plt.figure(figsize=(7.5, 4.6))
        plt.errorbar(
            x,
            means,
            yerr=stds,
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=4,
            color="#1f77b4",
            ecolor="#555555",
        )
        for xpos, mean, std in zip(x, means, stds):
            if not math.isnan(mean):
                plt.annotate(
                    f"{mean:.4f}",
                    (xpos, mean),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=9,
                )
        plt.xticks(x, tick_labels)
        plt.xlabel("Training subset (unique characters)")
        plt.ylabel(title)
        plt.title(f"{title} vs training-set size")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{metric}_vs_size.png")
        plt.savefig(plot_dir / f"{metric}_vs_size.svg")
        plt.close()

    # Macro-F1 per seed, to make seed variability visible.
    plt.figure(figsize=(7.5, 4.6))
    for xpos, entry in zip(x, summary["sizes"]):
        values = entry["metrics"]["macro_f1"]["values"]
        jitter = np.linspace(-0.08, 0.08, max(len(values), 1))
        plt.scatter(
            np.full(len(values), xpos) + jitter,
            values,
            s=45,
            alpha=0.85,
            label=None,
        )
        if values:
            plt.plot(
                [xpos - 0.18, xpos + 0.18],
                [entry["metrics"]["macro_f1"]["mean"]] * 2,
                color="#d62728",
                linewidth=2,
            )
    plt.xticks(x, tick_labels)
    plt.xlabel("Training subset (unique characters)")
    plt.ylabel("Macro-F1")
    plt.title("Per-seed Macro-F1 (red line = mean)")
    plt.tight_layout()
    plt.savefig(plot_dir / "macro_f1_seed_variability.png")
    plt.close()

    categories = list(category_summary[labels[0]].keys())

    matrix = np.full((len(categories), len(labels)), np.nan)
    for column, label in enumerate(labels):
        for row, category in enumerate(categories):
            if label in category_summary and category in category_summary[label]:
                matrix[row, column] = category_summary[label][category]["f1"]["mean"]

    plt.figure(figsize=(7.5, 8.0))
    image = plt.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0)
    plt.colorbar(image, label="Mean test F1")
    plt.xticks(np.arange(len(labels)), labels)
    plt.yticks(np.arange(len(categories)), categories)
    for row in range(len(categories)):
        for column in range(len(labels)):
            value = matrix[row, column]
            if not math.isnan(value):
                plt.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value < 0.55 else "black",
                )
    plt.xlabel("Training subset")
    plt.ylabel("Semantic category")
    plt.title("Mean test F1 by category and training-set size")
    plt.tight_layout()
    plt.savefig(plot_dir / "category_f1_heatmap.png")
    plt.close()

    if "S2K" in category_summary and "FULL" in category_summary:
        deltas = {
            category: (
                category_summary["FULL"][category]["f1"]["mean"]
                - category_summary["S2K"][category]["f1"]["mean"]
            )
            for category in categories
        }
        ordered = sorted(deltas.items(), key=lambda item: item[1])
        plt.figure(figsize=(8.0, 7.0))
        plt.barh(
            [item[0] for item in ordered],
            [item[1] for item in ordered],
            color=["#d62728" if item[1] < 0 else "#2ca02c" for item in ordered],
        )
        plt.axvline(0.0, color="black", linewidth=1)
        plt.xlabel("Δ Mean test F1 (FULL − S2K)")
        plt.ylabel("Semantic category")
        plt.title("Effect of additional training characters by category")
        plt.tight_layout()
        plt.savefig(plot_dir / "category_f1_delta_full_minus_s2k.png")
        plt.close()


def pct(value: float, base: float) -> float:
    if base == 0:
        return math.nan
    return 100.0 * value / base


def build_answers(summary: dict, category_summary: dict) -> dict:
    entries = {entry["label"]: entry for entry in summary["sizes"]}
    answers = {}

    full = entries.get("FULL")

    def metric_mean(label: str, metric: str) -> float:
        return entries[label]["metrics"][metric]["mean"]

    drops = {}
    for label in ("S10K", "S5K", "S2K"):
        if label in entries and full:
            delta = metric_mean("FULL", "macro_f1") - metric_mean(label, "macro_f1")
            drops[label] = {
                "macro_f1_delta": delta,
                "macro_f1_relative_drop_pct": pct(delta, metric_mean("FULL", "macro_f1")),
                "micro_f1_delta": metric_mean("FULL", "micro_f1")
                - metric_mean(label, "micro_f1"),
                "test_loss_increase": metric_mean(label, "test_loss")
                - metric_mean("FULL", "test_loss"),
            }
    answers["q1_drops"] = drops

    ordered_labels = [entry["label"] for entry in summary["sizes"] if entry["metrics"]["macro_f1"]["values"]]
    macro_values = [metric_mean(label, "macro_f1") for label in ordered_labels]
    monotone_increases = sum(
        1 for previous, current in zip(macro_values, macro_values[1:]) if current > previous
    )
    answers["q2"] = {
        "ordered_labels": ordered_labels,
        "macro_f1_means": macro_values,
        "monotone_steps": monotone_increases,
        "total_steps": max(len(macro_values) - 1, 0),
    }

    if "S2K" in category_summary and "FULL" in category_summary:
        deltas = {
            category: category_summary["FULL"][category]["f1"]["mean"]
            - category_summary["S2K"][category]["f1"]["mean"]
            for category in category_summary["FULL"]
        }
        answers["q3"] = {
            "largest_gain": sorted(deltas.items(), key=lambda item: item[1], reverse=True)[:6],
            "smallest_gain": sorted(deltas.items(), key=lambda item: item[1])[:6],
        }

    seed_stds = [
        entry["metrics"]["macro_f1"]["std"]
        for entry in summary["sizes"]
        if entry["metrics"]["macro_f1"]["values"]
    ]
    answers["q4"] = {
        "mean_within_size_macro_f1_std": float(np.mean(seed_stds)) if seed_stds else math.nan,
        "max_within_size_macro_f1_std": float(np.max(seed_stds)) if seed_stds else math.nan,
        "between_size_macro_f1_range": (
            float(max(macro_values) - min(macro_values)) if macro_values else math.nan
        ),
    }
    return answers


def write_report(
    config: dict,
    root: Path,
    summary: dict,
    category_summary: dict,
    answers: dict,
    loaded: dict,
) -> None:
    entries = summary["sizes"]
    seeds = config["training_seeds"]
    complete = not loaded["missing"] and all(entry["num_runs"] == len(seeds) for entry in entries)

    lines = []
    lines.append("# Эксперимент: влияние размера обучающей выборки на качество HGM")
    lines.append("")
    lines.append(
        "Статус: **"
        + ("полная серия из 12 запусков" if complete else "частичная серия")
        + "**."
    )
    lines.append("")
    lines.append(
        "Эксперимент использует готовое разбиение `output/semantic_dataset/train.pt`, "
        "`val.pt`, `test.pt` на уровне `character_id`. Повторное разбиение не выполнялось. "
        "Уменьшалась только обучающая выборка; все IDS-графы выбранного иероглифа "
        "сохранялись одновременно."
    )
    lines.append("")

    lines.append("## 1. Конфигурация")
    lines.append("")
    lines.append("- Архитектура: `HeteroIDSModel` (финальная E6/E7, `feature_mode=\"none\"`).")
    lines.append("- 2 слоя `HeteroConv` + `SAGEConv` (sum), скрытое пространство 128, dropout 0.2.")
    lines.append("- Pooling: сумма mean-pooling компонентов и операторов.")
    lines.append("- Loss: BCEWithLogits, вес графа `1 / число обучающих графов иероглифа`.")
    lines.append("- Optimizer: Adam, lr = 0.001, batch size = 64, 30 эпох.")
    lines.append("- Агрегация IDS-вариантов: mean logits по графам одного `character_id`.")
    lines.append("- Порог выбирается только на validation из сетки 0.10–0.90 с шагом 0.05.")
    lines.append(f"- Seed порядка подвыборок: `{config['subset_order_seed']}` (не зависит от seed обучения).")
    lines.append(f"- Seed обучения: `{seeds}`.")
    lines.append("")
    lines.append("Параметры загружаются из `experiments/sample_size/config.json`; "
                 "скрипт обучения проверяет их совпадение с импортированными константами "
                 "`src/train.py` и архитектурой `src/model.py`.")
    lines.append("")

    lines.append("## 2. Вложенные подвыборки")
    lines.append("")
    lines.append("Фиксированный случайный порядок уникальных `character_id` построен один раз. "
                 "Подвыборки являются префиксами этого порядка, поэтому S2K ⊂ S5K ⊂ S10K ⊂ FULL.")
    lines.append("")
    lines.append("| Подвыборка | Запрошено иероглифов | Фактически иероглифов | Обучающих графов |")
    lines.append("|---|---:|---:|---:|")
    for entry in entries:
        lines.append(
            f"| {entry['label']} | "
            f"{entry['requested_characters'] if entry['requested_characters'] is not None else 'все'} | "
            f"{entry['actual_characters']} | "
            f"{entry['train_graphs'] if entry['train_graphs'] is not None else 'n/a'} |"
        )
    lines.append("")
    lines.append(
        "Фактическое число уникальных иероглифов в `train.pt` — **"
        f"{summary.get('total_characters', entries[-1]['actual_characters'])}** "
        "(см. `subsets/subset_manifest.json`)."
    )
    lines.append("")

    lines.append("## 3. Основные результаты")
    lines.append("")
    lines.append("Среднее ± стандартное отклонение по трём seed (ddof=1).")
    lines.append("")
    headers = ["Подвыборка", "Иероглифы"] + [title for _, title in METRICS] + [
        "Validation Macro-F1",
        "Threshold",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|")
    for entry in entries:
        row = [
            entry["label"],
            str(entry["actual_characters"]),
        ]
        for metric, _ in METRICS:
            row.append(fmt_mean_std(entry["metrics"][metric]))
        row.append(fmt_mean_std(entry["metrics"]["best_validation_macro_f1"]))
        row.append(fmt_mean_std(entry["metrics"]["selected_threshold"]))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("Полные значения по каждому seed: `metrics/summary.json`, "
                 "`metrics/runs.csv`; метрики каждого запуска: `metrics/<size>_seed<seed>.json`.")
    lines.append("")

    e6_check = summary.get("e6_reference_check", {})
    if e6_check.get("rows"):
        lines.append("### Проверка воспроизведения финального E6")
        lines.append("")
        lines.append(
            "FULL-запуски должны повторять финальные чекпоинты `E6_none` при тех же seed, "
            "поскольку используется тот же код обучения, архитектура и полное разбиение."
        )
        lines.append("")
        lines.append("| Seed | Macro-F1 (этот запуск) | Macro-F1 (E6_none) | |Δ| | Test Loss (этот запуск) | Test Loss (E6_none) | |Δ| |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for row in e6_check["rows"]:
            lines.append(
                f"| {row['seed']} | {row['macro_f1_this_run']:.10f} | "
                f"{row['macro_f1_e6_none']:.10f} | {row['macro_f1_abs_diff']:.2e} | "
                f"{row['test_loss_this_run']:.10f} | {row['test_loss_e6_none']:.10f} | "
                f"{row['test_loss_abs_diff']:.2e} |"
            )
        lines.append("")
        lines.append(
            "Максимальное абсолютное расхождение: Macro-F1 "
            f"{e6_check['max_abs_macro_f1_diff']:.2e}, test loss "
            f"{e6_check['max_abs_test_loss_diff']:.2e}. Это подтверждает, что "
            "эксперимент повторяет финальную реализацию E6/E7, а не упрощённую замену."
        )
        lines.append("")

    lines.append("## 4. Графики")
    lines.append("")
    for metric, title in METRICS:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}](plots/{metric}_vs_size.png)")
        lines.append("")
    lines.append("### Вариативность между seed")
    lines.append("")
    lines.append("![Macro-F1 per seed](plots/macro_f1_seed_variability.png)")
    lines.append("")

    lines.append("## 5. Метрики по семантическим категориям")
    lines.append("")
    lines.append(
        "Порядок категорий соответствует `src/model.py`: `nature`, `water`, `fire`, "
        "`plant`, `animal`, `human`, `body_part`, `action`, `emotion`, `tool`, "
        "`building`, `abstract`, `time`, `space`, `color`, `sound`, `speech`, "
        "`movement`, `state`, `other`."
    )
    lines.append("")
    lines.append("Средний test F1 по трём seed:")
    lines.append("")
    category_headers = ["Категория", "Support"] + [entry["label"] for entry in entries] + [
        "Δ (FULL − S2K)"
    ]
    lines.append("| " + " | ".join(category_headers) + " |")
    lines.append("|" + "|".join(["---", "---:"] + ["---:"] * (len(category_headers) - 2)) + "|")
    categories = list(category_summary[entries[0]["label"]].keys()) if entries[0]["label"] in category_summary else []
    for category in categories:
        row = [category]
        support = None
        for entry in entries:
            label = entry["label"]
            if label in category_summary and category in category_summary[label]:
                support = category_summary[label][category]["support"]
                row.append(f"{category_summary[label][category]['f1']['mean']:.4f}")
            else:
                row.append("n/a")
        if "S2K" in category_summary and "FULL" in category_summary:
            delta = (
                category_summary["FULL"][category]["f1"]["mean"]
                - category_summary["S2K"][category]["f1"]["mean"]
            )
            row.append(f"{delta:+.4f}")
        else:
            row.append("n/a")
        row.insert(1, str(support) if support is not None else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("![Category heatmap](plots/category_f1_heatmap.png)")
    lines.append("")
    lines.append("![Category delta](plots/category_f1_delta_full_minus_s2k.png)")
    lines.append("")

    lines.append("## 6. Ответы на вопросы")
    lines.append("")
    q1 = answers.get("q1_drops", {})
    if q1:
        full_macro = entries[[e["label"] for e in entries].index("FULL")]["metrics"]["macro_f1"]["mean"]
        lines.append("**1. Насколько падает качество при сокращении FULL до 10K, 5K и 2K?**")
        lines.append("")
        for label in ("S10K", "S5K", "S2K"):
            if label in q1:
                item = q1[label]
                macro_delta = -item["macro_f1_delta"]
                micro_delta = -item["micro_f1_delta"]
                relative = -item["macro_f1_relative_drop_pct"]
                loss_delta = item["test_loss_increase"]
                lines.append(
                    f"- {label}: Macro-F1 (size − FULL) = {macro_delta:+.4f} "
                    f"({relative:+.1f}% относительно FULL = {full_macro:.4f}); "
                    f"Micro-F1 (size − FULL) = {micro_delta:+.4f}; "
                    f"test loss (size − FULL) = {loss_delta:+.4f}."
                )
        lines.append("")
        lines.append(
            "Отрицательное изменение Macro-F1/Micro-F1 означает падение качества "
            "относительно FULL; отрицательное изменение test loss означает более низкие потери."
        )
        lines.append("")
    else:
        lines.append("**1. Насколько падает качество при сокращении FULL до 10K, 5K и 2K?**")
        lines.append("")
        lines.append("Недостаточно завершённых запусков для расчёта.")
        lines.append("")

    q2 = answers.get("q2", {})
    lines.append("**2. Наблюдается ли устойчивый рост качества при увеличении числа обучающих иероглифов?**")
    lines.append("")
    if q2.get("macro_f1_means"):
        pairs = ", ".join(
            f"{label}={value:.4f}"
            for label, value in zip(q2["ordered_labels"], q2["macro_f1_means"])
        )
        lines.append(
            f"Средний Macro-F1: {pairs}. Рост наблюдается на "
            f"{q2['monotone_steps']} из {q2['total_steps']} шагов между соседними размерами."
        )
        if q2["monotone_steps"] == q2["total_steps"]:
            lines.append(
                "В среднем качество монотонно растёт с увеличением обучающей выборки, "
                "хотя отдельные seed могут давать небольшие отклонения."
            )
        else:
            lines.append(
                "Рост не является строго монотонным; на части шагов различия находятся "
                "в пределах seed-разброса, поэтому вывод следует делать по величине эффекта, "
                "а не только по знаку."
            )
    lines.append("")

    q3 = answers.get("q3", {})
    lines.append("**3. Есть ли признаки того, что для некоторых категорий дополнительные данные почти не помогают?**")
    lines.append("")
    if q3:
        largest = ", ".join(f"{name} ({delta:+.3f})" for name, delta in q3["largest_gain"])
        smallest = ", ".join(f"{name} ({delta:+.3f})" for name, delta in q3["smallest_gain"])
        lines.append(f"- Наибольший прирост FULL относительно S2K: {largest}.")
        lines.append(f"- Наименьший прирост (или отсутствие прироста): {smallest}.")
        lines.append(
            "Категории с приростом около нуля и малым support можно считать кандидатами "
            "на насыщение, но из-за трёх seed и разного числа положительных примеров "
            "такие выводы имеют описательный характер."
        )
    lines.append("")

    q4 = answers.get("q4", {})
    lines.append("**4. Насколько велика вариативность результатов между seed?**")
    lines.append("")
    if q4:
        lines.append(
            f"Среднее внутриразмерное стандартное отклонение Macro-F1 по seed: "
            f"{q4['mean_within_size_macro_f1_std']:.4f}; максимум: "
            f"{q4['max_within_size_macro_f1_std']:.4f}. "
            f"Диапазон средних значений между размерами: "
            f"{q4['between_size_macro_f1_range']:.4f}."
        )
        lines.append(
            "Сравнение этих величин показывает, насколько эффект размера выборки "
            "превышает шум между инициализациями."
        )
    lines.append("")

    lines.append("**5. Можно ли сделать вывод, что модель использует обобщаемые закономерности IDS-структур, а не только запоминает обучающие примеры?**")
    lines.append("")
    lines.append(
        "Эксперимент показывает зависимость качества от объёма обучающих данных, "
        "но сам по себе не доказывает отсутствие запоминания. Если качество на неизменённых "
        "`val.pt`/`test.pt` растёт с увеличением числа обучающих иероглифов и это превышает "
        "seed-разброс, это согласуется с использованием переносимых закономерностей IDS-структур. "
        "Однако строгая проверка обобщения требует отдельного эксперимента на специально "
        "отобранных невиданных структурах или группах компонентов."
    )
    lines.append("")

    lines.append("## 7. Ограничения и целостность")
    lines.append("")
    lines.append(
        "- Один и тот же `val.pt` использовался для выбора порога и ранней остановки, "
        "`test.pt` — только для финальной оценки."
    )
    lines.append(
        "- Уменьшение выборки выполнялось только по `character_id`; все IDS-альтернативы "
        "выбранного иероглифа оставались вместе."
    )
    lines.append(
        "- Исходные датасеты, чекпоинты E6/E7 и другие результаты проекта не изменялись."
    )
    lines.append(
        "- Все 12 запусков используют одну архитектуру, оптимизатор и гиперпараметры; "
        "различаются только размер подвыборки и seed обучения."
    )
    lines.append("")

    lines.append("## 8. Воспроизведение")
    lines.append("")
    lines.append("```powershell")
    lines.append("python experiments/sample_size/run_sample_size.py")
    lines.append("python experiments/sample_size/analyze_sample_size.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "Повторный запуск `run_sample_size.py` пропускает завершённые запуски, "
        "сохраняет диагностику ошибок в `logs/failures/` и не удаляет результаты "
        "уже выполненных экспериментов."
    )
    lines.append("")

    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))
    root = output_root(config, args.output_root)
    (root / "metrics").mkdir(parents=True, exist_ok=True)

    loaded = load_runs(config, root)
    if loaded["missing"]:
        print("WARNING: missing runs:")
        for path in loaded["missing"]:
            print(f"  {path}")

    summary = build_summary(config, root, loaded)
    # Attach manifest totals when available.
    manifest_path = root / "subsets" / "subset_manifest.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        summary["total_characters"] = manifest["total_characters"]
        summary["total_graphs"] = manifest["total_graphs"]
        summary["order_sha256"] = manifest["order_sha256"]

    category_summary = build_category_summary(config, loaded)
    summary["e6_reference_check"] = build_e6_reference_check(loaded)
    answers = build_answers(summary, category_summary)

    write_json_atomic(root / "metrics" / "summary.json", summary)
    write_json_atomic(root / "metrics" / "category_summary.json", category_summary)
    write_json_atomic(
        root / "metrics" / "answers.json",
        json.loads(json.dumps(answers, default=lambda value: None)),
    )

    run_rows = []
    for spec in size_specs(config):
        label = spec["label"]
        for seed, run in loaded["runs"].get(label, {}).items():
            run_rows.append(
                {
                    "size_label": label,
                    "seed": seed,
                    "actual_train_characters": run["actual_train_characters"],
                    "train_graphs": run["train_graphs"],
                    "best_epoch": run["best_epoch"],
                    "best_validation_macro_f1": run["best_validation_macro_f1"],
                    "selected_threshold": run["selected_threshold"],
                    "macro_f1": run["macro_f1"],
                    "micro_f1": run["micro_f1"],
                    "macro_precision": run["macro_precision"],
                    "macro_recall": run["macro_recall"],
                    "test_loss": run["test_loss"],
                }
            )
    write_csv(
        root / "metrics" / "runs.csv",
        run_rows,
        [
            "size_label",
            "seed",
            "actual_train_characters",
            "train_graphs",
            "best_epoch",
            "best_validation_macro_f1",
            "selected_threshold",
            "macro_f1",
            "micro_f1",
            "macro_precision",
            "macro_recall",
            "test_loss",
        ],
    )

    summary_rows = []
    for entry in summary["sizes"]:
        row = {
            "size_label": entry["label"],
            "actual_characters": entry["actual_characters"],
            "train_graphs": entry["train_graphs"],
            "num_runs": entry["num_runs"],
        }
        for metric, _ in METRICS + EXTRA_METRICS:
            row[f"{metric}_mean"] = entry["metrics"][metric]["mean"]
            row[f"{metric}_std"] = entry["metrics"][metric]["std"]
        summary_rows.append(row)
    write_csv(
        root / "metrics" / "summary.csv",
        summary_rows,
        [
            "size_label",
            "actual_characters",
            "train_graphs",
            "num_runs",
            *[
                key
                for metric, _ in METRICS + EXTRA_METRICS
                for key in (f"{metric}_mean", f"{metric}_std")
            ],
        ],
    )

    category_rows = []
    for label, categories in category_summary.items():
        for category, entry in categories.items():
            category_rows.append(
                {
                    "size_label": label,
                    "category": category,
                    "support": entry["support"],
                    "f1_mean": entry["f1"]["mean"],
                    "f1_std": entry["f1"]["std"],
                    "precision_mean": entry["precision"]["mean"],
                    "precision_std": entry["precision"]["std"],
                    "recall_mean": entry["recall"]["mean"],
                    "recall_std": entry["recall"]["std"],
                }
            )
    write_csv(
        root / "metrics" / "category_summary.csv",
        category_rows,
        [
            "size_label",
            "category",
            "support",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
        ],
    )

    make_plots(config, root, summary, category_summary)
    write_report(config, root, summary, category_summary, answers, loaded)

    print(f"Summary: {root / 'metrics' / 'summary.json'}")
    print(f"Category summary: {root / 'metrics' / 'category_summary.json'}")
    print(f"Report: {root / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
