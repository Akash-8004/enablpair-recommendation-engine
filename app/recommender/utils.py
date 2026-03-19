from __future__ import annotations

import re


def normalize_token(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_set(items: list[str]) -> set[str]:
    return {normalize_token(x) for x in (items or []) if normalize_token(x)}


def clamp01(x: float) -> float:
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return float(x)


def pct(x01: float) -> int:
    return int(round(clamp01(x01) * 100))

