from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "coach_id",
    "name",
    "expertise_areas",
    "coaching_style",
    "industries_served",
    "certifications",
    "languages",
    "years_of_experience",
    "profile_text",
]


def load_coaches_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Coaches CSV missing columns: {missing}")

    for col in [
        "expertise_areas",
        "coaching_style",
        "industries_served",
        "certifications",
        "languages",
    ]:
        df[col] = df[col].fillna("").astype(str).apply(_split_list_cell)

    df["years_of_experience"] = df["years_of_experience"].fillna(0).astype(int)
    df["profile_text"] = df["profile_text"].fillna("").astype(str)
    df["name"] = df["name"].fillna("").astype(str)
    df["coach_id"] = df["coach_id"].astype(str)

    return df


def _split_list_cell(cell: str) -> list[str]:
    cell = (cell or "").strip()
    if not cell:
        return []
    return [x.strip() for x in cell.split("|") if x.strip()]

