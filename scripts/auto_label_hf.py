import json
import os
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline

# ============================================================
# Конфигурация
# ============================================================
# ВАЖНО: модель скачается при первом запуске (~1.6 ГБ).
# Убедись, что у тебя достаточно места на диске.
MODEL_NAME = "facebook/bart-large-mnli"

CATEGORIES = [
    "nature", "water", "fire", "plant", "animal", "human",
    "body_part", "action", "emotion", "tool", "building",
    "abstract", "time", "space", "color", "sound",
    "speech", "movement", "state", "other"
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data/definitions.json"
OUTPUT_FILE = PROJECT_ROOT / "data/semantic_labels.json"
CACHE_FILE = PROJECT_ROOT / "data/labeling_cache_hf.json"

# Порог уверенности: если модель не уверена ни в одной категории,
# ставим "other" (индекс 19). Подбери под свои данные (0.3–0.5).
CONFIDENCE_THRESHOLD = 0.35
MAX_LABELS = 3  # Сколько максимум категорий оставлять на иероглиф


def main():
    # 1. Загружаем модель (при первом запуске скачается)
    print(f"Загрузка модели {MODEL_NAME}...")
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "zero-shot-classification",
        model=MODEL_NAME,
        device=device,
    )
    print(f"Модель загружена. Используется: {'GPU' if device == 0 else 'CPU'}")

    # 2. Загружаем кэш
    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"Загружен кэш: {len(cache)} иероглифов уже размечено.")

    # 3. Загружаем определения
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Файл {INPUT_FILE} не найден. Запусти build_definitions.py!")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        definitions = json.load(f)

    # 4. Фильтруем уже размеченные
    to_process = {
        char_id: defn
        for char_id, defn in definitions.items()
        if char_id not in cache
    }
    print(f"Всего для разметки: {len(to_process)} иероглифов.")

    # 5. Основной цикл
    for char_id, definition in tqdm(to_process.items(), desc="HF-разметка"):
        try:
            # Классифицируем определение иероглифа по нашим категориям
            result = classifier(
                definition,
                candidate_labels=CATEGORIES,
                multi_label=True,  # Разрешаем несколько категорий
                hypothesis_template="This Chinese character means {}.",
            )

            # Отбираем категории с достаточной уверенностью
            selected_indices = []
            for label, score in zip(result["labels"], result["scores"]):
                if score >= CONFIDENCE_THRESHOLD and len(selected_indices) < MAX_LABELS:
                    selected_indices.append(CATEGORIES.index(label))

            # Если ничего не прошло порог — ставим "other"
            if not selected_indices:
                selected_indices = [CATEGORIES.index("other")]

            cache[char_id] = selected_indices

            # Сохраняем кэш каждые 100 записей
            if len(cache) % 100 == 0:
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)

        except Exception as e:
            print(f"\nОшибка на {char_id}: {e}. Пропускаем.")
            continue

    # 6. Финальное сохранение
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    print(f"\nГотово! Размечено {len(cache)} иероглифов. Файл: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()