from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.predictor import DEFAULT_MODEL_PATH, PredictionResult, Predictor


def print_prediction(prediction: PredictionResult) -> None:
    alt_info = (
        f"альтернатив IDS: {len(prediction.expressions)}: "
        f"{', '.join(prediction.expressions)}"
    )
    print(f"\nПредсказание для '{prediction.query}' ({alt_info}):")
    if prediction.note:
        print(f"  Примечание: {prediction.note}")
    print(f"  Порог модели: {prediction.threshold:.2f}")
    for cat, prob in prediction.results:
        bar = "█" * int(prob * 20)
        mark = "*" if prob >= prediction.threshold else " "
        print(f"  {mark} {cat:<10} : {prob * 100:>5.1f}% {bar}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Предсказание семантических категорий китайских иероглифов по IDS."
    )
    parser.add_argument(
        "queries",
        nargs="*",
        help="Иероглифы или IDS-выражения для предсказания (если не заданы — интерактивный режим).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Путь к checkpoint модели.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Загрузка словарей, CJKVI-IDS и модели...")
    predictor = Predictor(model_path=args.checkpoint)

    print(f"Устройство: {predictor.device}")
    print(f"Загружено записей IDS: {len(predictor.char_to_ids)}")

    if args.queries:
        for raw_query in args.queries:
            query = raw_query.strip()
            if not query:
                continue
            try:
                prediction = predictor.predict(query)
            except ValueError as exc:
                print(f"\n{exc}")
                continue
            print_prediction(prediction)
        return

    print("\n" + "=" * 50)
    print("HeteroIDS (E0-E7 untyped)")
    print("=" * 50)
    print("Введите иероглиф или IDS (или 'exit' для выхода): ")

    while True:
        try:
            query = input("\nИероглиф: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход...")
            break

        if query.lower() in ["exit", "quit"]:
            print("Выход...")
            break
        if not query:
            continue

        try:
            prediction = predictor.predict(query)
        except ValueError as exc:
            print(str(exc))
            continue

        print_prediction(prediction)

    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПринудительное завершение.")
        sys.exit(0)
