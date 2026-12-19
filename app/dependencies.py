"""FastAPI dependency accessors.

The concrete analyzer, extractor and store instances live on ``app.state`` (wired up in
`app.main.create_app`). Routes depend on these small accessor functions, which
gives tests two clean injection points: pass fakes to `create_app`, or override
these dependencies via ``app.dependency_overrides``.
"""

from __future__ import annotations

from fastapi import Request

from app.analyzer import DocumentAnalyzer, FieldExtractor
from app.config import Settings
from app.storage import AnalysisStore


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_analyzer(request: Request) -> DocumentAnalyzer:
    analyzer: DocumentAnalyzer = request.app.state.analyzer
    return analyzer


def get_extractor(request: Request) -> FieldExtractor:
    extractor: FieldExtractor = request.app.state.extractor
    return extractor


def get_store(request: Request) -> AnalysisStore:
    store: AnalysisStore = request.app.state.store
    return store
