"""API routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

import app as app_package
from app.analyzer import (
    AnalyzerConfigurationError,
    AnalyzerError,
    AnalyzerRateLimitError,
    AnalyzerResponseError,
    AnalyzerUnavailableError,
    DocumentAnalyzer,
)
from app.config import Settings
from app.dependencies import get_analyzer, get_settings, get_store
from app.parsing import (
    DocumentParsingError,
    UnsupportedFileTypeError,
    extract_text,
)
from app.schemas import AnalysisRecord, AnalysisSummary, ErrorResponse, HealthResponse
from app.storage import AnalysisStore

router = APIRouter(prefix="/api", tags=["analysis"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
AnalyzerDep = Annotated[DocumentAnalyzer, Depends(get_analyzer)]
StoreDep = Annotated[AnalysisStore, Depends(get_store)]


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=app_package.__version__)


@router.post(
    "/analyze",
    response_model=AnalysisRecord,
    status_code=status.HTTP_201_CREATED,
    responses={
        413: {"model": ErrorResponse, "description": "File or document too large"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Document could not be parsed"},
        429: {"model": ErrorResponse, "description": "Upstream rate limit"},
        502: {"model": ErrorResponse, "description": "Analysis failed upstream"},
        503: {"model": ErrorResponse, "description": "Analyzer unavailable"},
    },
)
def analyze_document(
    file: UploadFile,
    settings: SettingsDep,
    analyzer: AnalyzerDep,
    store: StoreDep,
) -> AnalysisRecord:
    """Upload a document (.txt, .md or .pdf) and receive a structured analysis."""
    # Deliberately a plain `def`: FastAPI runs it in a worker thread, so PDF parsing,
    # the synchronous Claude call and the SQLite write never block the event loop.
    filename = file.filename or "upload"

    data = file.file.read()
    if len(data) > settings.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the maximum size of {settings.max_file_bytes} bytes.",
        )

    try:
        text = extract_text(filename, data)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        ) from exc
    except DocumentParsingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    if len(text) > settings.max_doc_chars:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Document text is too long ({len(text)} characters; "
                f"limit is {settings.max_doc_chars}). Split it and try again."
            ),
        )

    try:
        result = analyzer.analyze(text, filename)
    except AnalyzerRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)
        ) from exc
    except (AnalyzerConfigurationError, AnalyzerUnavailableError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except (AnalyzerResponseError, AnalyzerError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return store.save(filename=filename, char_count=len(text), result=result)


@router.get("/history", response_model=list[AnalysisSummary])
def list_history(settings: SettingsDep, store: StoreDep) -> list[AnalysisSummary]:
    """List previous analyses, newest first."""
    return store.list_summaries(limit=settings.history_limit)


@router.get(
    "/history/{analysis_id}",
    response_model=AnalysisRecord,
    responses={404: {"model": ErrorResponse}},
)
def get_analysis(analysis_id: str, store: StoreDep) -> AnalysisRecord:
    """Fetch a single stored analysis by id."""
    record = store.get(analysis_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found."
        )
    return record


@router.delete(
    "/history/{analysis_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
def delete_analysis(analysis_id: str, store: StoreDep) -> None:
    """Delete a stored analysis."""
    if not store.delete(analysis_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found."
        )
