import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data/cjkvi/characters.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data/cjkvi/audit_report.json"


def analyze_tree(node, stats, depth=0):
    stats["max_depth"] = max(
        stats["max_depth"],
        depth,
    )

    if node["type"] == "component":
        stats["components"][node["value"]] += 1
        stats["component_depths"][depth] += 1
        return

    operator = node["value"]

    stats["operators"][operator] += 1
    stats["operator_depths"][depth] += 1

    for child in node["children"]:
        analyze_tree(child, stats, depth + 1)


def create_stats():

    return {
        "operators": Counter(),
        "components": Counter(),
        "operator_depths": Counter(),
        "component_depths": Counter(),
        "max_depth": 0,
    }


def audit_dataset():

    stats = create_stats()

    character_count = 0
    alternative_count = 0
    failed_count = 0

    multiple_alternatives = 0
    structurally_different = 0

    max_alternatives = 0
    alternative_distribution = Counter()

    examples_multiple = []

    with INPUT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            record = json.loads(line)

            character_count += 1

            alternatives = record["alternatives"]

            alternative_count += len(alternatives)

            max_alternatives = max(
                max_alternatives,
                len(alternatives),
            )

            alternative_distribution[
                len(alternatives)
            ] += 1

            if len(alternatives) > 1:

                multiple_alternatives += 1

            valid_alternatives = []

            for alternative in alternatives:

                if alternative["status"] != "parsed":
                    failed_count += 1
                    continue

                tree = alternative["structure"]

                analyze_tree(
                    tree,
                    stats,
                )

                valid_alternatives.append(
                    alternative["expression"]
                )

            unique_structures = set(
                valid_alternatives
            )

            if len(unique_structures) > 1:

                structurally_different += 1

                if len(examples_multiple) < 30:
                    examples_multiple.append({
                        "character": record["character"],
                        "unicode": record["unicode"],
                        "alternatives": sorted(
                            unique_structures
                        ),
                    })

    report = {
        "dataset": {
            "characters": character_count,
            "alternatives": alternative_count,
            "failed_alternatives": failed_count,
            "characters_with_multiple_alternatives":
                multiple_alternatives,
            "characters_with_different_structures":
                structurally_different,
            "maximum_alternatives_per_character":
                max_alternatives,
        },

        "alternative_distribution": {
            str(k): v
            for k, v in sorted(
                alternative_distribution.items()
            )
        },

        "operator_frequency": dict(
            stats["operators"].most_common()
        ),

        "top_100_components": dict(
            stats["components"].most_common(100)
        ),

        "operator_depth_distribution": {
            str(k): v
            for k, v in sorted(
                stats["operator_depths"].items()
            )
        },

        "component_depth_distribution": {
            str(k): v
            for k, v in sorted(
                stats["component_depths"].items()
            )
        },

        "maximum_tree_depth": stats["max_depth"],

        "examples_multiple_structures":
            examples_multiple,
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(json.dumps(
        report["dataset"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nOperator frequency:")

    print(json.dumps(
        report["operator_frequency"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nTop 20 components:")

    print(json.dumps(
        dict(
            stats["components"].most_common(20)
        ),
        ensure_ascii=False,
        indent=2,
    ))

    print(f"\nFull report: {OUTPUT_FILE}")


if __name__ == "__main__":
    audit_dataset()
