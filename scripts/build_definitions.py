import json
import urllib.request
import zipfile
import io
import os
from pathlib import Path

# Конфигурация
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UNIHAN_URL = "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip"
OUTPUT_FILE = DATA_DIR / "definitions.json"
TARGET_FILE = "Unihan_Readings.txt"

def download_and_extract():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Скачивание {UNIHAN_URL}...")
    try:
        # Скачиваем архив в память
        req = urllib.request.Request(UNIHAN_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            zip_data = response.read()
    except Exception as e:
        print(f"Ошибка при скачивании: {e}")
        return False

    print("Распаковка и парсинг...")
    definitions = {}
    
    try:
        # Открываем zip прямо из памяти
        with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
            if TARGET_FILE not in z.namelist():
                print(f"Ошибка: В архиве нет файла {TARGET_FILE}")
                return False
                
            with z.open(TARGET_FILE) as f:
                # Читаем построчно, декодируя из utf-8
                for line in io.TextIOWrapper(f, encoding='utf-8'):
                    if line.startswith("U+"):
                        parts = line.strip().split("\t")
                        # Формат: U+XXXX \t kDefinition \t Определение
                        if len(parts) >= 3 and parts[1] == "kDefinition":
                            char_id = parts[0]
                            definition = parts[2]
                            definitions[char_id] = definition
                            
    except Exception as e:
        print(f"Ошибка при распаковке или парсинге: {e}")
        return False

    print(f"Найдено определений: {len(definitions)}")
    
    print(f"Сохранение в {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(definitions, f, ensure_ascii=False, indent=2)
        
    print("Готово! Файл definitions.json успешно создан.")
    return True

if __name__ == "__main__":
    download_and_extract()