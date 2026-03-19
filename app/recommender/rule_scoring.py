from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.models.schemas import CoacheeProfile, RoleLevel
from app.recommender.utils import clamp01, normalize_set, normalize_token


@dataclass(frozen=True)
class RuleScoreResult:
    score01: float
    reasons: list[str]
    components: dict[str, float]


ROLE_ORDER: dict[RoleLevel, int] = {
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
    "manager": 5,
    "director": 6,
    "vp": 7,
    "cxo": 8,
}


def hard_filter(coachee: CoacheeProfile, coaches_df: pd.DataFrame) -> pd.DataFrame:
    lang = normalize_token(coachee.language)
    if not lang:
        return coaches_df

    def _has_lang(langs: list[str]) -> bool:
        return lang in normalize_set(langs)

    mask = coaches_df["languages"].apply(_has_lang)
    return coaches_df[mask].copy()


def score_rules(coachee: CoacheeProfile, coach_row: pd.Series) -> RuleScoreResult:
    weights = {
        "industry": 0.22,
        "coaching_style": 0.20,
        "certifications": 0.10,
        "experience": 0.22,
        "role_alignment": 0.26,
    }

    coachee_industry = normalize_token(coachee.industry)
    coach_industries = normalize_set(coach_row.get("industries_served", []))
    industry_score = 1.0 if (coachee_industry and coachee_industry in coach_industries) else 0.0

    pref_style = normalize_set(coachee.preferred_coaching_style)
    coach_style = normalize_set(coach_row.get("coaching_style", []))
    style_overlap = _overlap_jaccard(pref_style, coach_style)
    coaching_style_score = style_overlap

    coachee_role = coachee.role_level
    role_alignment_score = _role_alignment_score(coachee_role, coach_row.get("years_of_experience", 0))

    exp_score = _experience_score(coach_row.get("years_of_experience", 0), coachee_role)

    coach_certs = normalize_set(coach_row.get("certifications", []))
    cert_score = 0.0
    if coach_certs:
        cert_score = 1.0

    components = {
        "industry": industry_score,
        "coaching_style": coaching_style_score,
        "certifications": cert_score,
        "experience": exp_score,
        "role_alignment": role_alignment_score,
    }

    score = 0.0
    for k, w in weights.items():
        score += w * components[k]
    score = clamp01(score)

    reasons: list[str] = []
    if industry_score >= 1.0:
        reasons.append(f"Industry match ({coachee.industry})")
    if coaching_style_score >= 0.5 and pref_style:
        reasons.append("Preferred coaching style alignment")
    if cert_score >= 1.0 and coach_certs:
        reasons.append("Has relevant certifications")
    if exp_score >= 0.7:
        reasons.append(f"Strong experience fit ({int(coach_row.get('years_of_experience', 0))} yrs)")
    if role_alignment_score >= 0.7:
        reasons.append("Good role-level alignment")

    return RuleScoreResult(score01=score, reasons=reasons, components=components)


def _overlap_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    return inter / union if union else 0.0


def _experience_score(years: int, role_level: RoleLevel) -> float:
    years = int(years or 0)
    expected = {
        "junior": 2,
        "mid": 4,
        "senior": 7,
        "lead": 8,
        "manager": 8,
        "director": 10,
        "vp": 12,
        "cxo": 15,
    }[role_level]

    if years >= expected:
        return 1.0
    if expected <= 0:
        return 0.0
    return clamp01(years / expected)


def _role_alignment_score(role_level: RoleLevel, years: int) -> float:
    years = int(years or 0)
    coach_seniority = _infer_role_level_from_years(years)
    coachee_rank = ROLE_ORDER[role_level]
    coach_rank = ROLE_ORDER[coach_seniority]

    if coach_rank >= coachee_rank:
        diff = coach_rank - coachee_rank
        return clamp01(1.0 - 0.08 * diff)
    return 0.4


def _infer_role_level_from_years(years: int) -> RoleLevel:
    if years >= 15:
        return "cxo"
    if years >= 12:
        return "vp"
    if years >= 10:
        return "director"
    if years >= 8:
        return "manager"
    if years >= 7:
        return "lead"
    if years >= 5:
        return "senior"
    if years >= 3:
        return "mid"
    return "junior"

