from __future__ import annotations

from app.recommender.utils import pct


def build_explanation(
    coach_name: str,
    rule_reasons: list[str],
    embedding_sim01: float,
) -> str:
    parts: list[str] = []

    if rule_reasons:
        parts.extend(rule_reasons[:3])

    if embedding_sim01 >= 0.70:
        parts.append(f"High semantic alignment with goals/development areas ({pct(embedding_sim01)}% similarity)")
    elif embedding_sim01 >= 0.55:
        parts.append(f"Good semantic alignment with goals/development areas ({pct(embedding_sim01)}% similarity)")

    if not parts:
        parts.append("Overall good fit across profile attributes")

    return f"{coach_name} recommended because: " + "; ".join(parts) + "."

