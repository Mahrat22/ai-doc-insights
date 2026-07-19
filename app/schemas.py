"""Pydantic v2 request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Sentiment = Literal["positive", "neutral", "negative", "mixed"]


class AnalysisResult(BaseModel):
    """The structured analysis produced by the language model."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Concise 2-4 sentence summary of the document.")
    key_points: list[str] = Field(description="The most important points, 3-7 items.")
    sentiment: Sentiment = Field(description="Overall sentiment of the document.")
    tone: str = Field(description="Short description of the document's tone, e.g. 'formal'.")
    action_items: list[str] = Field(
        default_factory=list,
        description="Concrete follow-up actions suggested by the document (may be empty).",
    )


class AnalysisRecord(BaseModel):
    """A stored analysis: metadata plus the model's structured output."""

    id: str
    filename: str
    created_at: datetime
    char_count: int = Field(description="Number of characters of extracted text analyzed.")
    result: AnalysisResult


class AnalysisSummary(BaseModel):
    """Lightweight listing entry for the history view."""

    id: str
    filename: str
    created_at: datetime
    char_count: int
    summary: str
    sentiment: Sentiment


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ErrorResponse(BaseModel):
    detail: str
