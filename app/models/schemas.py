from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


RoleLevel = Literal["junior", "mid", "senior", "lead", "manager", "director", "vp", "cxo"]


class CoachProfile(BaseModel):
    coach_id: str
    name: str
    expertise_areas: list[str] = Field(default_factory=list)
    coaching_style: list[str] = Field(default_factory=list)
    industries_served: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    years_of_experience: int = 0
    profile_text: str = ""


class CoacheeProfile(BaseModel):
    goals: list[str] = Field(default_factory=list)
    industry: str = ""
    role_level: RoleLevel = "mid"
    development_areas: list[str] = Field(default_factory=list)
    preferred_coaching_style: list[str] = Field(default_factory=list)
    language: str = "English"


class RecommendationItem(BaseModel):
    coach_id: str
    coach_name: str
    match_score_pct: int = Field(ge=0, le=100)
    explanation: str


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendationItem]

