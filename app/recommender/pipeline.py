from __future__ import annotations

import pandas as pd

from app.models.schemas import CoacheeProfile, RecommendationItem
from app.recommender.embeddings import EmbeddingIndex
from app.recommender.explanations import build_explanation
from app.recommender.rule_scoring import hard_filter, score_rules
from app.recommender.utils import clamp01, pct


def recommend_top_k(
    coachee: CoacheeProfile,
    coaches_df: pd.DataFrame,
    embedding_index: EmbeddingIndex,
    k: int = 5,
    rule_weight: float = 0.65,
    embedding_weight: float = 0.35,
) -> list[RecommendationItem]:
    rule_weight, embedding_weight = _normalize_weights(rule_weight, embedding_weight)

    filtered = hard_filter(coachee, coaches_df)
    if filtered.empty:
        filtered = coaches_df

    query_text = _coachee_query_text(coachee)
    sim_map = embedding_index.similarity_scores(query_text)

    scored: list[tuple[float, RecommendationItem]] = []
    for _, row in filtered.iterrows():
        rule = score_rules(coachee, row)

        sim = sim_map.get(str(row["coach_id"]), 0.0)
        sim01 = _cosine_to_01(sim)

        final01 = clamp01(rule_weight * rule.score01 + embedding_weight * sim01)

        coach_name = str(row.get("name", ""))
        explanation = build_explanation(
            coach_name=coach_name,
            rule_reasons=rule.reasons,
            embedding_sim01=sim01,
        )

        item = RecommendationItem(
            coach_id=str(row["coach_id"]),
            coach_name=coach_name,
            match_score_pct=pct(final01),
            explanation=explanation,
        )
        scored.append((final01, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]


def _coachee_query_text(coachee: CoacheeProfile) -> str:
    goals = "; ".join(coachee.goals or [])
    dev = "; ".join(coachee.development_areas or [])
    style = "; ".join(coachee.preferred_coaching_style or [])
    return (
        f"Industry: {coachee.industry}. "
        f"Role level: {coachee.role_level}. "
        f"Goals: {goals}. "
        f"Development areas: {dev}. "
        f"Preferred coaching style: {style}."
    )


def _cosine_to_01(cos_sim: float) -> float:
    # sentence-transformers cosine can be in [-1, 1]; map to [0, 1] for combination.
    return clamp01((float(cos_sim) + 1.0) / 2.0)


def _normalize_weights(rule_w: float, emb_w: float) -> tuple[float, float]:
    s = float(rule_w) + float(emb_w)
    if s <= 0:
        return 0.65, 0.35
    return float(rule_w) / s, float(emb_w) / s

