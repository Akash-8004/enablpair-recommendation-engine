# Coach–Coachee Matchmaking Recommendation Engine
## | EnablPair |

An MVP recommendation engine that accepts a **coachee profile** and returns the **Top 5** matching coaches with:

- **coach name**
- **match score (%)**
- **short explanation** (why they were recommended)

This implementation is optimized for the assignment constraints (roughly **1k–10k coaches** and **5–10s** response time) using a **hybrid approach**:

- **rule-based scoring** for structured attributes (industry, coaching style, experience, role alignment)
- **embedding similarity** for semantic matching between coachee goals/development areas and coach free-text profile

---

## Architecture Overview

### Architecture diagram

```mermaid
flowchart TD
  A[Client<br/>Swagger UI / REST client] -->|POST /recommendations| B[FastAPI service]
  B -->|startup| C[State builder<br/>build_state()]
  C --> D[Load coach data<br/>data/coaches.csv → pandas]
  C --> E[EmbeddingIndex]
  E -->|load or build| F[(data/coach_embeddings.npy)]
  E --> G[Sentence-Transformers model<br/>all-MiniLM-L6-v2]

  B --> H[Recommendation pipeline<br/>recommend_top_k()]
  H --> I[Hard filter<br/>language]
  H --> J[Rule scoring<br/>industry/style/experience/role]
  H --> K[Semantic similarity<br/>E @ q]
  H --> L[Score fusion<br/>0.65 rules + 0.35 embeddings]
  H --> M[Explanation builder]
  H --> N[Top 5 response]
```

![Architecture diagram](docs/screenshots/architecture-diagram.jpg)

### High-level flow

1. **API receives coachee profile** (`POST /recommendations`) and validates it with Pydantic
2. **Startup-time state building** loads coach data and prepares an embedding index
3. **Candidate filtering** (language) reduces the search space (with a safe fallback)
4. **Scoring + ranking** combines rules + semantic similarity into one final score
5. **Explanations** are generated from top rule signals + semantic similarity strength

### Components

- **API layer**: `app/main.py`, `app/api/routes.py`
- **State / startup**: `app/core/state.py` (`build_state()` loads data + embeddings once)
- **Data loading**: `app/data/loader.py` (CSV → typed dataframe; parses pipe-separated lists)
- **Recommender**:
  - `app/recommender/rule_scoring.py` (language hard-filter + structured scoring)
  - `app/recommender/embeddings.py` (Sentence-Transformers model + `.npy` cache)
  - `app/recommender/pipeline.py` (score fusion + Top K)
  - `app/recommender/explanations.py` (human-readable “why”)
- **Schemas**: `app/models/schemas.py` (request/response contract)

---

## Approach Used

### Hybrid ranking (rules + embeddings)

For each coach that passes filtering:

- **Rule score** (0–1): weighted mix of structured matches
- **Embedding similarity**: cosine similarity between:
  - coachee query text (built from goals + development areas + preferred style + role/industry)
  - coach `profile_text` embedding

Final score uses a weighted fusion:

```text
final01 = 0.65 * rule_score01 + 0.35 * embedding_score01
match_score_pct = round(final01 * 100)
```

### Why explanations are reliable

Explanations come from:

- the **top rule reasons** that actually contributed (industry match, experience fit, etc.)
- a **semantic alignment label** when similarity is meaningfully high

---

## Design Decisions

- **FastAPI with a tiny surface area**: only `/health` and `/recommendations` to keep review/demo simple.
- **Build state once at startup**: load CSV + build/load embeddings in `build_state()` so requests are only scoring/ranking.
- **Language as a hard constraint (with fallback)**:
  - filter to coaches who speak the requested language
  - if the filter eliminates everyone, fall back to the full dataset to avoid empty demo results
- **Embedding caching to hit latency targets**:
  - embeddings are stored in `data/coach_embeddings.npy`
  - warm runs avoid recomputing vectors
- **Simple, explainable rule scoring**:
  - fixed weights for readability and predictability in review setting

### Key trade-offs (why this approach)

- **Hybrid (rules + embeddings)**:
  - **Pros**: rules capture structured constraints and give clear reasons; embeddings handle fuzzy goal/profile matching.
  - **Trade-off**: slightly more complexity than pure rules, and less direct control than rules-only.
- **Brute-force similarity for 1k–10k**:
  - **Pros**: simplest and fast enough at this scale (normalized matrix-vector dot product).
  - **Trade-off**: for much larger coach counts, an ANN/vector index is needed.
- **Fixed weights vs learned weights**:
  - **Pros**: deterministic and easy to explain in an internship review.
  - **Trade-off**: not automatically optimized without feedback data.
- **CSV/in-memory vs database**:
  - **Pros**: zero infrastructure, easy to run locally.
  - **Trade-off**: not ideal for frequent updates, complex filtering, and high concurrency.

---

## Scalability Considerations

### Works well for 1k–10k coaches (current scope)

- **Rule scoring**: linear scan over filtered coaches (fast in pandas)
- **Semantic scoring**: matrix-vector dot product \(E @ q\) on normalized embeddings (fast in NumPy)
- **Warm-start performance**: `.npy` cache avoids embedding recomputation

### Practical next steps beyond the MVP

- **Faster retrieval at higher scale**: replace brute-force similarity with ANN (FAISS/ScaNN) or a vector DB
- **Incremental embedding refresh**: background job on data updates instead of rebuild-at-startup
- **More filters**: timezone, availability, price, session format, niche tags
- **Learned weighting**: train weights from feedback (accept/reject, ratings, outcomes)
- **Quality measurement**: offline evaluation set + metrics (NDCG@K, MRR, coverage)

### Suggestions to scale for 100,000 users

At 100k users, the primary constraints become **concurrency**, **data freshness**, and **low-latency retrieval** under load. A practical scale-up plan:

- **Store coach profiles in a database** (e.g., Postgres) for reliable updates and indexed filtering.
- **Use a vector index for retrieval**:
  - ANN index (FAISS/ScaNN) or a managed vector DB to retrieve Top N candidates quickly.
  - Keep embeddings updated via an async pipeline.
- **Split into retrieval + reranking**:
  - Stage 1: filters + vector search → Top 100–500 candidates.
  - Stage 2: rerank with rules (and optionally an LLM reranker) → Top 5.
- **Background jobs for embeddings**:
  - On coach profile updates, enqueue an embedding job (queue + worker) and update the vector index.
- **Caching**:
  - Cache common queries / segment-level results; optionally cache coachee embeddings.
  - Use Redis for hot results if the product allows it.
- **Horizontal scaling + reliability**:
  - Run multiple API replicas behind a load balancer.
  - Add rate limiting, timeouts, observability (p95 latency, error rate), and tracing.

---

## Setup Instructions (Run or Review)

### 1. Clone and install

```bash
git clone https://github.com/Akash-8004/enablpair-recommendation-engine.git
cd enablpair-recommendation-engine
python -m venv .venv
```

Activate venv:

- Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

- macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Quick local check (no server)

Runs the recommender against `data/sample_coachee.json` and prints Top 5:

```bash
python scripts/evaluate.py
```

### 3. Run the API

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8010
```

Swagger UI:

```text
http://127.0.0.1:8010/docs
```

---

## API Usage

### Endpoint

- `POST /recommendations` → Top 5 recommendations (score + explanation)
- `GET /health` → health check

### Sample request (`data/sample_coachee.json` shape)

- `goals`: string[]
- `industry`: string
- `role_level`: one of `junior|mid|senior|lead|manager|director|vp|cxo`
- `development_areas`: string[]
- `preferred_coaching_style`: string[]
- `language`: string

Example:

```json
{
  "goals": ["Become a stronger product leader", "Improve executive presence"],
  "industry": "Fintech",
  "role_level": "senior",
  "development_areas": ["Stakeholder management", "Strategic prioritization"],
  "preferred_coaching_style": ["Structured", "Socratic", "Accountability"],
  "language": "English"
}
```

### Sample response (shape)

```json
{
  "recommendations": [
    {
      "coach_id": "C001",
      "coach_name": "Coach A",
      "match_score_pct": 92,
      "explanation": "Coach A recommended because: Industry match (Fintech); Strong experience fit (12 yrs); High semantic alignment with goals/development areas (81% similarity)."
    }
  ]
}
```

### Call from PowerShell

```powershell
$body = Get-Content -Raw .\data\sample_coachee.json
Invoke-RestMethod -Uri "http://127.0.0.1:8010/recommendations" -Method POST -ContentType "application/json" -Body $body
```

### Screenshots (Swagger UI)

![Swagger UI request](docs/screenshots/swagger-request.png)

![Swagger UI response](docs/screenshots/swagger-response.png)

---

## Data Contracts

### Coach dataset (`data/coaches.csv`)

Required columns (see `app/data/loader.py`):

- `coach_id` (string)
- `name` (string)
- `expertise_areas` (pipe-separated list, e.g. `Leadership|OKRs|Communication`)
- `coaching_style` (pipe-separated list)
- `industries_served` (pipe-separated list)
- `certifications` (pipe-separated list)
- `languages` (pipe-separated list)
- `years_of_experience` (int)
- `profile_text` (string, used for embeddings)

### Configuration defaults

Defaults live in `app/core/config.py`:

- `coaches_csv_path`: `data/coaches.csv`
- `embedding_model_name`: `sentence-transformers/all-MiniLM-L6-v2`
- `embedding_cache_path`: `data/coach_embeddings.npy`

---

## Reproducibility and Performance Notes

- **Embedding cache**: `data/coach_embeddings.npy` (used by default)
- **Benchmarking** (measures embedding build/load + single recommendation time):

```bash
python scripts/benchmark.py --coaches-csv data/coaches_synth_10000.csv
```

- **Synthetic datasets** (to simulate 1k–10k coaches):

```bash
python scripts/generate_synthetic_coaches.py --n 1000 --out data/coaches_synth_1000.csv
python scripts/generate_synthetic_coaches.py --n 5000 --out data/coaches_synth_5000.csv
python scripts/generate_synthetic_coaches.py --n 10000 --out data/coaches_synth_10000.csv
```

---

## Project Structure

```text
EnablPair/
|-- app/
|   |-- api/               # FastAPI routes
|   |-- core/              # config + startup state
|   |-- data/              # CSV loader
|   |-- models/            # Pydantic schemas
|   `-- recommender/       # scoring + embeddings + pipeline
|-- data/                  # datasets + embedding caches + sample input
|-- scripts/               # evaluate / benchmark / synthetic data generator
|-- requirements.txt
`-- README.md
```

---

## Approximate Time Spent


```text
Approximate time spent: 6-8 hours
```
