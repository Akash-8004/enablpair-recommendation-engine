import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.data.loader import load_coaches_dataframe
from app.models.schemas import CoacheeProfile
from app.recommender.embeddings import EmbeddingIndex
from app.recommender.pipeline import recommend_top_k


def main() -> None:
    coaches_df = load_coaches_dataframe(settings.coaches_csv_path)
    emb = EmbeddingIndex(
        model_name=settings.embedding_model_name,
        cache_path=settings.embedding_cache_path,
        id_column=settings.id_column,
        text_column=settings.text_column,
    )
    emb.build_or_load(coaches_df)

    coachee_path = Path("data/sample_coachee.json")
    coachee = CoacheeProfile.model_validate(json.loads(coachee_path.read_text(encoding="utf-8")))

    recs = recommend_top_k(coachee=coachee, coaches_df=coaches_df, embedding_index=emb, k=5)

    for i, r in enumerate(recs, 1):
        print(f"{i}. {r.coach_name} - Match Score: {r.match_score_pct}% - {r.explanation}")


if __name__ == "__main__":
    main()

