from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


@dataclass
class EmbeddingIndex:
    model_name: str
    cache_path: str
    id_column: str
    text_column: str

    _model: SentenceTransformer | None = None
    _ids: list[str] | None = None
    _embeddings: np.ndarray | None = None  # shape: (n, d) L2-normalized

    def build_or_load(self, coaches_df: pd.DataFrame) -> None:
        cache_ok = os.path.exists(self.cache_path)
        if cache_ok:
            try:
                self._ids = coaches_df[self.id_column].astype(str).tolist()
                embs = np.load(self.cache_path)
                if embs.shape[0] == len(self._ids):
                    self._embeddings = _l2_normalize(embs.astype(np.float32))
                    return
            except Exception:
                pass

        self._ensure_model()
        texts = coaches_df[self.text_column].fillna("").astype(str).tolist()
        self._ids = coaches_df[self.id_column].astype(str).tolist()
        embs = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        self._embeddings = embs

        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        np.save(self.cache_path, self._embeddings)

    def similarity_scores(self, query_text: str) -> dict[str, float]:
        if self._embeddings is None or self._ids is None:
            raise RuntimeError("EmbeddingIndex not built.")

        self._ensure_model()
        q = self._model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)[0]

        sims = self._embeddings @ q  # cosine similarity due to normalization
        return {cid: float(s) for cid, s in zip(self._ids, sims)}

    def close(self) -> None:
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom

