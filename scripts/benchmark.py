import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.data.loader import load_coaches_dataframe
from app.models.schemas import CoacheeProfile
from app.recommender.embeddings import EmbeddingIndex
from app.recommender.pipeline import recommend_top_k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coaches-csv", type=str, required=True, help="Path to coaches CSV (e.g., data/coaches_synth_10000.csv)")
    ap.add_argument("--coachee-json", type=str, default="data/sample_coachee.json", help="Coachee profile JSON")
    ap.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-Transformers model name",
    )
    ap.add_argument("--cache", type=str, default="", help="Embedding cache path (default: data/coach_embeddings_<n>.npy)")
    ap.add_argument("--k", type=int, default=5, help="Top K recommendations")
    args = ap.parse_args()

    coaches_path = Path(args.coaches_csv)
    df = load_coaches_dataframe(str(coaches_path))
    n = len(df)

    cache_path = args.cache.strip()
    if not cache_path:
        cache_path = f"data/coach_embeddings_{n}.npy"

    emb = EmbeddingIndex(
        model_name=args.model,
        cache_path=cache_path,
        id_column="coach_id",
        text_column="profile_text",
    )

    t0 = time.perf_counter()
    emb.build_or_load(df)
    t_build = time.perf_counter() - t0

    coachee = CoacheeProfile.model_validate(json.loads(Path(args.coachee_json).read_text(encoding="utf-8")))

    t1 = time.perf_counter()
    recs = recommend_top_k(coachee=coachee, coaches_df=df, embedding_index=emb, k=args.k)
    t_reco = time.perf_counter() - t1

    print(f"Dataset size: {n} coaches")
    print(f"Embedding build/load time: {t_build:.2f}s (cache: {cache_path})")
    print(f"Single recommendation time: {t_reco:.3f}s (Top {args.k})")
    print("")
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r.coach_name} - Match Score: {r.match_score_pct}% - {r.explanation}")


if __name__ == "__main__":
    main()

