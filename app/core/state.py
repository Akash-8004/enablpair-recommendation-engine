from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.core.config import settings
from app.data.loader import load_coaches_dataframe
from app.recommender.embeddings import EmbeddingIndex


@dataclass
class AppState:
    coaches_df: pd.DataFrame
    embedding_index: EmbeddingIndex

    def close(self) -> None:
        self.embedding_index.close()


def build_state() -> AppState:
    coaches_df = load_coaches_dataframe(settings.coaches_csv_path)

    embedding_index = EmbeddingIndex(
        model_name=settings.embedding_model_name,
        cache_path=settings.embedding_cache_path,
        id_column=settings.id_column,
        text_column=settings.text_column,
    )
    embedding_index.build_or_load(coaches_df)

    return AppState(coaches_df=coaches_df, embedding_index=embedding_index)

