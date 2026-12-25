from __future__ import annotations

from statistics import mean

from ..text import normalize_title


def title_coverage(gold_titles: list[str], retrieved_titles: list[str]) -> float:
    if not gold_titles:
        return 0.0
    retrieved = {normalize_title(title) for title in retrieved_titles}
    hit = sum(1 for title in gold_titles if normalize_title(title) in retrieved)
    return hit / len(gold_titles)


def citation_recall(gold_titles: list[str], citations: list[str]) -> float | None:
    if not citations:
        return None
    if not gold_titles:
        return 0.0
    cited = {normalize_title(title) for title in citations}
    hit = sum(1 for title in gold_titles if normalize_title(title) in cited)
    return hit / len(gold_titles)


def average(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return mean(present) if present else None
