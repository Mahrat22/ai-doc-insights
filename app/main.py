"""Application factory and ASGI entry point."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

import app as app_package
from app.analyzer import ClaudeAnalyzer, DocumentAnalyzer, FieldExtractor
from app.config import Settings
from app.routes import router
from app.storage import AnalysisStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(
    settings: Settings | None = None,
    *,
    analyzer: DocumentAnalyzer | None = None,
    extractor: FieldExtractor | None = None,
    store: AnalysisStore | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    `analyzer`, `extractor` and `store` are injectable so tests can supply fakes;
    when omitted, production implementations are created from `settings`.
    """
    settings = settings or Settings.from_env()

    application = FastAPI(
        title="AI Doc Insights",
        description=(
            "Upload a text or PDF document and receive an AI-generated summary, "
            "key points, sentiment/tone, and suggested action items."
        ),
        version=app_package.__version__,
    )

    application.state.settings = settings
    claude = ClaudeAnalyzer(model=settings.model)  # connects only when first used
    application.state.analyzer = analyzer or claude
    application.state.extractor = extractor or claude
    application.state.store = store or AnalysisStore(settings.db_path)

    application.include_router(router)

    if STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return application


# Run with factory mode so importing this module has no side effects
# (no database file is created until an app is actually built):
#
#   uvicorn app.main:create_app --factory --reload
