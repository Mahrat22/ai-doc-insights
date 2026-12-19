"""Grounded field extraction: the model answers, this code checks its quotes.

The model must back every value with a quote copied from the document. Whether
that quote really is in the document is decided here, by plain string matching,
so an invented quote cannot pass just because the model sounds confident.

What "verified" means: the quote exists in the extracted text. It does not mean
the value was read correctly from that quote.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.analyzer import FieldExtractor
from app.schemas import ExtractedField, FieldSpec, ModelField


def extract_verified_fields(
    extractor: FieldExtractor, text: str, filename: str, fields: Sequence[FieldSpec]
) -> list[ExtractedField]:
    """Extract `fields` from the document and mark each one verified or unverified.

    Raises:
        AnalyzerError: If the model call fails or its output is unusable.
    """
    normalized_text = _normalize(text)
    return [
        _verify(answer, normalized_text) for answer in extractor.extract(text, filename, fields)
    ]


def quote_in_document(quote: str, text: str) -> bool:
    """Whether `quote` appears in `text`, ignoring case and whitespace differences."""
    return _contains(_normalize(text), _normalize(quote))


def _verify(answer: ModelField, normalized_text: str) -> ExtractedField:
    # A null value is a claim that the document says nothing, which no quote can prove.
    verified = (
        answer.value is not None
        and answer.evidence is not None
        and _contains(normalized_text, _normalize(answer.evidence))
    )
    return ExtractedField(
        name=answer.name,
        value=answer.value,
        evidence=answer.evidence,
        status="verified" if verified else "unverified",
    )


def _normalize(text: str) -> str:
    """Collapse whitespace runs (PDF line breaks, for example) and ignore case."""
    return " ".join(text.split()).casefold()


def _contains(normalized_text: str, normalized_quote: str) -> bool:
    """Substring match that may not start or end inside a word or number.

    A plain `in` would accept "5 mg" as a quote from "25 mg" or "2.5 mg".
    """
    if not normalized_quote:
        return False  # the empty string is "in" every document
    pattern = re.escape(normalized_quote)
    if re.match(r"\w", normalized_quote):
        pattern = r"(?<!\w)" + pattern
    if re.match(r"\d", normalized_quote):
        pattern = r"(?<!\d[.,])" + pattern
    if re.search(r"\w\Z", normalized_quote):
        pattern += r"(?!\w)"
    if re.search(r"\d\Z", normalized_quote):
        pattern += r"(?![.,]\d)"
    return re.search(pattern, normalized_text) is not None
