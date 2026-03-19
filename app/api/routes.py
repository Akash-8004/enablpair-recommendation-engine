from fastapi import APIRouter, Request

from app.models.schemas import CoacheeProfile, RecommendationResponse
from app.recommender.pipeline import recommend_top_k

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(payload: CoacheeProfile, request: Request) -> RecommendationResponse:
    state = request.app.state.state
    recs = recommend_top_k(
        coachee=payload,
        coaches_df=state.coaches_df,
        embedding_index=state.embedding_index,
        k=5,
    )
    return RecommendationResponse(recommendations=recs)

