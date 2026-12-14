
import json
import re
import urllib.request
import unicodedata

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# Configuration
# ============================================================

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "cjkvi/cjkvi-ids/master/ids.txt"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data/cjkvi"

RAW_FILE = DATA_DIR / "ids.txt"
OUTPUT_FILE = DATA_DIR / "characters.jsonl"
REPORT_FILE = DATA_DIR / "report.json"

UNICODE_PATTERN = re.compile(
    r"U\+([0-9A-Fa-f]{4,6})"
)

VARIANT_PATTERN = re.compile(
    r"\[([A-Za-z]+)\]$"
)


# ============================================================
# IDS grammar
# ============================================================

IDS_OPERATORS = {
    "⿰", "⿱", "⿲", "⿳",
    "⿴", "⿵", "⿶", "⿷",
    "⿸", "⿹", "⿺", "⿻",
}

OPERATOR_ARITY = {
    "⿰": 2,
    "⿱": 2,
    "⿲": 3,
    "⿳": 3,
    "⿴": 2,
    "⿵": 2,
    "⿶": 2,
    "⿷": 2,
    "⿸": 2,
    "⿹": 2,
    "⿺": 2,
    "⿻": 2,
}


# ============================================================
# IDS Parser
# ============================================================

class IDSParser:

    def __init__(
        self,
        ids_string: str,
        max_depth: int = 100,
    ):
        self.ids_string = ids_string
        self.max_depth = max_depth
        self.pos = 0

    def parse(self) -> Dict[str, Any]:

        self.pos = 0

        if not self.ids_string:
            raise ValueError("Empty IDS expression.")

        tree = self._parse_node(0)

        if self.pos != len(self.ids_string):
            raise ValueError(
                f"Unexpected trailing content: "
                f"{self.ids_string[self.pos:]!r}"
            )

        return tree

    def _parse_node(self, depth: int) -> Dict[str, Any]:

        if depth > self.max_depth:
            raise ValueError("Maximum nesting depth exceeded.")

        if self.pos >= len(self.ids_string):
            raise ValueError("Unexpected end of IDS.")

        char = self.ids_string[self.pos]

        if char in IDS_OPERATORS:

            self.pos += 1

            children = [
                self._parse_node(depth + 1)
                for _ in range(OPERATOR_ARITY[char])
            ]

            return {
                "type": "operator",
                "value": char,
                "children": children,
            }

        if char == "&":
            raise ValueError(
                "Entity references are not supported "
                "by the initial CJKVI IDS parser."
            )

        self.pos += 1

        return {
            "type": "component",
            "value": char,
            "children": [],
        }


# ============================================================
# Unicode utilities
# ============================================================

def is_han_character(character: str) -> bool:

    if len(character) != 1:
        return False

    name = unicodedata.name(character, "")

    return (
        "CJK UNIFIED IDEOGRAPH" in name
        or "CJK COMPATIBILITY IDEOGRAPH" in name
    )


def get_unicode_codepoint(character: str) -> str:

    return f"U+{ord(character):04X}"


# ============================================================
# IDS alternative processing
# ============================================================

def parse_ids_alternative(
    raw_ids: str,
) -> Dict[str, Any]:

    raw_ids = raw_ids.strip()

    variant_tags = []

    match = VARIANT_PATTERN.search(raw_ids)

    if match:
        variant_tags = [
            tag.upper()
            for tag in re.findall(
                r"[A-Za-z]+",
                match.group(1),
            )
        ]

        ids_expression = raw_ids[:match.start()].strip()

    else:
        ids_expression = raw_ids

    result = {
        "raw": raw_ids,
        "expression": ids_expression,
        "variant_tags": variant_tags,
        "status": "parsed",
        "structure": None,
        "error": None,
    }

    try:
        result["structure"] = IDSParser(
            ids_expression
        ).parse()

    except (ValueError, TypeError, RecursionError) as exc:

        result["status"] = "error"
        result["error"] = str(exc)

    return result


# ============================================================
# Dataset line parser
# ============================================================

def parse_dataset_line(
    line: str,
    line_number: int,
) -> Optional[Dict[str, Any]]:

    line = line.rstrip("\r\n")

    if not line or line.startswith("#"):
        return None

    fields = line.split("\t")

    if len(fields) < 3:
        raise ValueError(
            f"Line {line_number}: expected at least 3 fields."
        )

    codepoint_field = fields[0].strip()
    character = fields[1].strip()

    match = UNICODE_PATTERN.fullmatch(codepoint_field)

    if not match:
        raise ValueError(
            f"Line {line_number}: invalid codepoint "
            f"{codepoint_field!r}"
        )

    codepoint = int(match.group(1), 16)

    if codepoint > 0x10FFFF:
        raise ValueError(
            f"Line {line_number}: codepoint out of range."
        )

    if 0xD800 <= codepoint <= 0xDFFF:
        raise ValueError(
            f"Line {line_number}: surrogate codepoint."
        )

    if len(character) != 1:
        raise ValueError(
            f"Line {line_number}: expected one Unicode character."
        )

    if ord(character) != codepoint:
        raise ValueError(
            f"Line {line_number}: character/codepoint mismatch."
        )

    if not is_han_character(character):
        return {
            "excluded": True,
            "reason": "not_han_character",
        }

    raw_alternatives = [
        field.strip()
        for field in fields[2:]
        if field.strip()
    ]

    alternatives = [
        parse_ids_alternative(raw)
        for raw in raw_alternatives
    ]

    return {
        "character": character,
        "unicode": get_unicode_codepoint(character),
        "source": "cjkvi-ids",
        "alternatives": alternatives,
        "alternative_count": len(alternatives),
        "status": (
            "parsed"
            if alternatives and all(
                item["status"] == "parsed"
                for item in alternatives
            )
            else "partial_or_error"
        ),
    }


# ============================================================
# Download
# ============================================================

def download_dataset(
    destination: Path,
    force: bool = False,
) -> None:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() and not force:
        print(f"Using existing file: {destination}")
        return

    print("Downloading CJKVI-IDS...")

    request = urllib.request.Request(
        SOURCE_URL,
        headers={
            "User-Agent": "HGM-IDS-Research/1.0"
        },
    )

    with urllib.request.urlopen(request) as response:
        content = response.read()

    destination.write_bytes(content)

    print(
        f"Downloaded {len(content):,} bytes "
        f"to {destination}"
    )


# ============================================================
# Dataset processing
# ============================================================

def process_dataset(
    source_file: Path,
    output_file: Path,
    report_file: Path,
) -> Dict[str, Any]:

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    stats = Counter()
    errors = []

    total_alternatives = 0
    successful_alternatives = 0

    with (
        source_file.open("r", encoding="utf-8") as source,
        output_file.open("w", encoding="utf-8") as output,
    ):

        for line_number, line in enumerate(source, start=1):

            stats["total_lines"] += 1

            if line.startswith("#") or not line.strip():
                stats["comment_or_empty_lines"] += 1
                continue

            try:
                record = parse_dataset_line(
                    line,
                    line_number,
                )

                if record is None:
                    continue

                if record.get("excluded"):
                    stats["excluded_non_han"] += 1
                    continue

                stats["han_characters"] += 1

                total_alternatives += record[
                    "alternative_count"
                ]

                for alternative in record["alternatives"]:

                    if alternative["status"] == "parsed":
                        successful_alternatives += 1
                        stats["parsed_alternatives"] += 1
                    else:
                        stats["failed_alternatives"] += 1

                        errors.append({
                            "line": line_number,
                            "character": record["character"],
                            "ids": alternative["raw"],
                            "error": alternative["error"],
                        })

                stats[
                    f"character_status_{record['status']}"
                ] += 1

                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

            except (ValueError, TypeError) as exc:

                stats["invalid_lines"] += 1

                errors.append({
                    "line": line_number,
                    "error": str(exc),
                    "raw": line.rstrip("\r\n"),
                })

    report = {
        "source": SOURCE_URL,
        "source_file": str(source_file),
        "statistics": dict(stats),
        "alternative_statistics": {
            "total": total_alternatives,
            "parsed": successful_alternatives,
            "failed": (
                total_alternatives - successful_alternatives
            ),
        },
        "errors": errors,
    }

    with report_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return report


# ============================================================
# Main
# ============================================================

def main():

    download_dataset(RAW_FILE)

    report = process_dataset(
        source_file=RAW_FILE,
        output_file=OUTPUT_FILE,
        report_file=REPORT_FILE,
    )

    print("\nProcessing completed.")

    print(
        json.dumps(
            report["statistics"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nAlternative statistics:")

    print(
        json.dumps(
            report["alternative_statistics"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print(f"\nDataset: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
