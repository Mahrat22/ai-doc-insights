"""API routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status
from pydantic import ValidationError

import app as app_package
from app.analyzer import (
    AnalyzerConfigurationError,
    AnalyzerError,
    AnalyzerRateLimitError,
    AnalyzerUnavailableError,
    DocumentAnalyzer,
    FieldExtractor,
)
from app.config import Settings
from app.dependencies import get_analyzer, get_extractor, get_settings, get_store
from app.extraction import extract_verified_fields
from app.parsing import (
    DocumentParsingError,
    UnsupportedFileTypeError,
    extract_text,
)
from app.schemas import (
    AnalysisRecord,
    AnalysisSummary,
    ErrorResponse,
    ExtractionResponse,
    FieldSpec,
    FieldSpecList,
    HealthResponse,
)
from app.storage import AnalysisStore

router = APIRouter(prefix="/api", tags=["analysis"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
AnalyzerDep = Annotated[DocumentAnalyzer, Depends(get_analyzer)]
ExtractorDep = Annotated[FieldExtractor, Depends(get_extractor)]
StoreDep = Annotated[AnalysisStore, Depends(get_store)]


def parse_field_specs(
    fields: Annotated[
        str,
        Form(description='JSON list: [{"name": "diagnosis", "description": "Main diagnosis"}]'),
    ],
) -> list[FieldSpec]:
    """Parse the `fields` form value; multipart forms carry it as a JSON string."""
    try:
        return FieldSpecList.model_validate_json(fields).root
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'fields'}: {error['msg']}"
            for error in exc.errors()
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid field spec: {problems}",
        ) from exc


FieldSpecsDep = Annotated[list[FieldSpec], Depends(parse_field_specs)]

DOCUMENT_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "File or document too large"},
    415: {"model": ErrorResponse, "description": "Unsupported file type"},
    422: {"model": ErrorResponse, "description": "Document could not be parsed"},
    429: {"model": ErrorResponse, "description": "Upstream rate limit"},
    502: {"model": ErrorResponse, "description": "Analysis failed upstream"},
    503: {"model": ErrorResponse, "description": "Analyzer unavailable"},
}


def _read_document(file: UploadFile, settings: Settings) -> tuple[str, str]:
    """Return the filename and extracted text of an upload, enforcing the size limits."""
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

    return filename, text


def _upstream_http_error(exc: AnalyzerError) -> HTTPException:
    """Map an analyzer failure onto the HTTP status the client should see."""
    if isinstance(exc, AnalyzerRateLimitError):
        code = status.HTTP_429_TOO_MANY_REQUESTS
    elif isinstance(exc, (AnalyzerConfigurationError, AnalyzerUnavailableError)):
        code = status.HTTP_503_SERVICE_UNAVAILABLE
    else:
        code = status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=code, detail=str(exc))


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=app_package.__version__)


@router.post(
    "/analyze",
    response_model=AnalysisRecord,
    status_code=status.HTTP_201_CREATED,
    responses=DOCUMENT_ERROR_RESPONSES,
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
    filename, text = _read_document(file, settings)

    try:
        result = analyzer.analyze(text, filename)
    except AnalyzerError as exc:
        raise _upstream_http_error(exc) from exc

    return store.save(filename=filename, char_count=len(text), result=result)


@router.post(
    "/extract",
    response_model=ExtractionResponse,
    responses={
        **DOCUMENT_ERROR_RESPONSES,
        422: {"model": ErrorResponse, "description": "Unreadable document or invalid field spec"},
    },
)
def extract_fields(
    file: UploadFile,
    fields: FieldSpecsDep,
    settings: SettingsDep,
    extractor: ExtractorDep,
) -> ExtractionResponse:
    """Extract the requested fields, each with a quote checked against the document.

    Nothing is stored: the result exists only in this response.
    """
    filename, text = _read_document(file, settings)

    try:
        extracted = extract_verified_fields(extractor, text, filename, fields)
    except AnalyzerError as exc:
        raise _upstream_http_error(exc) from exc

    return ExtractionResponse(filename=filename, char_count=len(text), fields=extracted)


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
