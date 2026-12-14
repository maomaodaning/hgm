import json
import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm import tqdm

# ============================================================
# Настройка логирования
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# Конфигурация
# ============================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("Не задан DEEPSEEK_API_KEY. Экспортируй его в терминале.")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1" # Официальный эндпоинт
)

# Список категорий (индексы от 0 до N-1)
CATEGORIES = [
    "nature", "water", "fire", "plant", "animal", "human", 
    "body_part", "action", "emotion", "tool", "building", 
    "abstract", "time", "space", "color", "sound", 
    "speech", "movement", "state", "other"
]
CATEGORIES_STR = "\n".join([f"{i}: {cat}" for i, cat in enumerate(CATEGORIES)])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data/definitions.json"   # Файл с исходными определениями
OUTPUT_FILE = PROJECT_ROOT / "data/semantic_labels.json"
CACHE_FILE = PROJECT_ROOT / "data/labeling_cache.json" # Для сохранения прогресса

# ============================================================
# Утилиты парсинга ответа LLM
# ============================================================
def extract_json_list(text: str) -> List[int]:
    """
    Извлекает список чисел из ответа LLM, игнорируя мусор.
    Поддерживает форматы: "[1, 2]", "1, 2", "1 и 2" (словами не поддерживаем, требуем строгий промпт).
    """
    # Ищем всё, что похоже на массив JSON
    match = re.search(r'\[([\d\s,]+)\]', text)
    if match:
        try:
            return json.loads(f"[{match.group(1)}]")
        except json.JSONDecodeError:
            pass
            
    # Фоллбэк: ищем просто числа через запятую
    nums = re.findall(r'\b\d+\b', text)
    if nums:
        return [int(n) for n in nums]
    
    raise ValueError(f"Не удалось извлечь список индексов из ответа: {text}")

# ============================================================
# Запрос к DeepSeek с retry-логикой
# ============================================================
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    before_sleep=lambda retry_state: logger.warning(
        f"Ошибка API, попытка {retry_state.attempt_number}..."
    )
)
def query_deepseek(character: str, definition: str) -> List[int]:
    prompt = f"""Ты — эксперт по китайской письменности.
Иероглиф: {character}
Значение (глосса): {definition}

Выбери от 1 до 3 семантических категорий, которые лучше всего описывают суть этого иероглифа, из следующего списка:
{CATEGORIES_STR}

Верни ответ СТРОГО в виде JSON-массива с индексами. Без лишнего текста.
Пример правильного ответа: [0, 5]
"""
    
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "Ты возвращаешь только валидный JSON массив."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1, # Низкая температура для детерминированности
        max_tokens=20
    )
    
    content = response.choices[0].message.content.strip()
    return extract_json_list(content)

# ============================================================
# Основной цикл разметки
# ============================================================
def main():
    # 1. Загрузка кэша (если скрипт уже запускался)
    cache: Dict[str, List[int]] = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        logger.info(f"Загружен кэш: {len(cache)} иероглифов уже размечено.")

    # 2. Загрузка исходных данных (character_id -> definition)
    # Предполагается, что есть словарь вида {"U+6CB3": "river; stream"}
    if not INPUT_FILE.exists():
        logger.error(f"Файл {INPUT_FILE} не найден!")
        return
        
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        definitions = json.load(f)

    # 3. Фильтрация тех, кого еще нет в кэше
    to_process = {
        char_id: defn 
        for char_id, defn in definitions.items() 
        if char_id not in cache
    }
    
    logger.info(f"Всего для разметки: {len(to_process)} иероглифов.")

    # 4. Пакетная обработка с tqdm
    # (DeepSeek API имеет rate limits. Если начнет ругаться на 429, 
    # использовать time.sleep(0.1) в цикле или асинхронный запуск).
    
    for char_id, definition in tqdm(to_process.items(), desc="Разметка"):
        try:
            # Извлекаем сам иероглиф из char_id (U+6CB3 -> chr(0x6CB3))
            char = chr(int(char_id.replace("U+", ""), 16))
            
            labels = query_deepseek(char, definition)
            
            # Валидация: проверяем, что индексы в пределах допустимого
            valid_labels = [idx for idx in labels if 0 <= idx < len(CATEGORIES)]
            
            if not valid_labels:
                logger.warning(f"Модель вернула пустые/невалидные индексы для {char_id}. Ставлю 'other' (19).")
                valid_labels = [19] # Индекс "other"
                
            cache[char_id] = valid_labels
            
            # Сбрасываем кэш каждые 100 записей, чтобы не потерять прогресс
            if len(cache) % 100 == 0:
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)
                    
        except Exception as e:
            logger.error(f"Критическая ошибка на {char_id}: {e}. Пропускаем.")
            continue

    # 5. Финальное сохранение
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
        
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    logger.info(f"Разметка завершена! Всего в датасете: {len(cache)} иероглифов.")

if __name__ == "__main__":
    main()