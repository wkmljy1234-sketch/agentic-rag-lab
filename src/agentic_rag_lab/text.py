from __future__ import annotations

import re
import string
from collections import Counter


_ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
_PUNCT = set(string.punctuation)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", re.IGNORECASE)


def normalize_answer(value: str) -> str:
    value = value.lower().replace("\n", " ")
    value = "".join(ch for ch in value if ch not in _PUNCT)
    value = _ARTICLES.sub(" ", value)
    return " ".join(value.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def tokenize(value: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(value)]


def normalize_title(value: str) -> str:
    return " ".join(tokenize(value.replace("_", " ")))


def extract_citations(value: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"\[([^\[\]]{2,120})\]", value):
        citation = " ".join(match.group(1).split())
        key = normalize_title(citation)
        if key and key not in seen and key not in {"yes", "no"}:
            seen.add(key)
            found.append(citation)
    return found


def strip_citations(value: str) -> str:
    return " ".join(re.sub(r"\s*\[[^\[\]]{2,120}\]", "", value).split())
