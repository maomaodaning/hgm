"""Parsing and validation of positive semantic category queries."""

from __future__ import annotations

from dataclasses import dataclass

from src.model import CATEGORIES

CATEGORY_INDEX: dict[str, int] = {
    category: index for index, category in enumerate(CATEGORIES)
}


@dataclass(frozen=True)
class CategoryQuery:
    """An ordered, deduplicated set of positive categories from the project schema."""

    categories: tuple[str, ...]

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(CATEGORY_INDEX[category] for category in self.categories)

    @property
    def text(self) -> str:
        return ", ".join(self.categories)

    @classmethod
    def parse(cls, text: str) -> "CategoryQuery":
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Semantic query is empty. Provide one or more categories, "
                "for example: water, nature, movement"
            )

        categories: list[str] = []
        seen: set[str] = set()

        for token in text.split(","):
            normalized = token.strip().lower()
            if not normalized or normalized in seen:
                continue
            if normalized not in CATEGORY_INDEX:
                valid = ", ".join(CATEGORIES)
                raise ValueError(
                    f"Unknown semantic category: {token.strip()!r}. "
                    f"Valid categories: {valid}"
                )
            seen.add(normalized)
            categories.append(normalized)

        if not categories:
            raise ValueError(
                "Semantic query is empty. Provide one or more categories, "
                "for example: water, nature, movement"
            )

        return cls(categories=tuple(categories))
