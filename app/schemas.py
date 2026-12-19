"""Pydantic v2 request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

Sentiment = Literal["positive", "neutral", "negative", "mixed"]
VerificationStatus = Literal["verified", "unverified"]

MAX_FIELDS = 30  # keeps a full answer, quotes included, inside the output token limit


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


class FieldSpec(BaseModel):
    """One field the caller wants extracted from a document."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)
    description: str = Field(
        min_length=1, max_length=500, description="What the field means, in plain words."
    )


class FieldSpecList(RootModel[list[FieldSpec]]):
    """The caller's field spec: a JSON list of uniquely named fields."""

    root: list[FieldSpec] = Field(min_length=1, max_length=MAX_FIELDS)

    @field_validator("root")
    @classmethod
    def _names_are_unique(cls, fields: list[FieldSpec]) -> list[FieldSpec]:
        names = [field.name for field in fields]
        if len(set(names)) != len(names):
            raise ValueError("field names must be unique")
        return fields


class ModelField(BaseModel):
    """One field as answered by the language model, before its quote is checked."""

    model_config = ConfigDict(extra="forbid")

    name: str
    # No defaults: the model must write an explicit null, not silently skip a key.
    value: str | None
    evidence: str | None


class ModelExtraction(BaseModel):
    """The full extraction reply expected from the language model."""

    model_config = ConfigDict(extra="forbid")

    fields: list[ModelField]


class ExtractedField(BaseModel):
    """One extracted field plus the result of checking its quote."""

    name: str
    value: str | None = Field(description="The value, or null if the document does not state it.")
    evidence: str | None = Field(description="Quote the model gave as the source of the value.")
    status: VerificationStatus = Field(
        description=(
            "'verified' if the evidence quote was found in the document text. "
            "This confirms the quote, not that the value was read correctly from it."
        )
    )


class ExtractionResponse(BaseModel):
    """The result of a field extraction, in the order the fields were requested."""

    filename: str
    char_count: int = Field(description="Number of characters of extracted text searched.")
    fields: list[ExtractedField]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ErrorResponse(BaseModel):
    detail: str
