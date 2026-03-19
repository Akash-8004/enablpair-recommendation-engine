from pydantic import BaseModel


class Settings(BaseModel):
    coaches_csv_path: str = "data/coaches.csv"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_path: str = "data/coach_embeddings.npy"
    id_column: str = "coach_id"
    text_column: str = "profile_text"


settings = Settings()

