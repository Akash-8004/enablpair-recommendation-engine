from fastapi import FastAPI

from app.api.routes import router as api_router
from app.core.state import AppState, build_state


def create_app() -> FastAPI:
    app = FastAPI(
        title="Coach–Coachee Matchmaking Recommendation Engine (MVP)",
        version="0.1.0",
        description="Hybrid recommendation: structured rule scoring + semantic embeddings similarity.",
    )

    @app.on_event("startup")
    def _startup() -> None:
        app.state.state = build_state()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        state: AppState | None = getattr(app.state, "state", None)
        if state is not None:
            state.close()

    app.include_router(api_router)
    return app


app = create_app()

