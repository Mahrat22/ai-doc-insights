# AI Doc Insights

Upload a text or PDF document and get back a structured, AI-generated analysis:
a concise **summary**, the **key points**, the document's **sentiment and
tone**, and suggested **action items** — powered by the
[Claude API](https://platform.claude.com/) and served by a fully typed FastAPI
backend with a zero-build-step web UI.

![CI](https://github.com/Mahrat22/ai-doc-insights/actions/workflows/ci.yml/badge.svg)

## Features

- **Document upload** — `.txt`, `.md` and `.pdf` (text extraction via `pypdf`)
- **Structured LLM analysis** — Claude is prompted to return strict JSON, which
  is validated against a Pydantic schema before anything is stored or returned
- **Grounded field extraction** — ask for specific fields and get each value with
  a supporting quote that code has checked against the document
- **History** — every analysis is persisted to SQLite and browsable via the API
  and the UI
- **Resilient Claude integration** — typed error hierarchy, retry with
  exponential backoff + jitter for rate limits / timeouts / 5xx, one corrective
  retry when the output is invalid, fail-fast for client errors
- **Clean testability** — the LLM client sits behind a `Protocol`; the whole
  test suite runs with fakes, no API key or network required
- **Tooling** — `ruff` (lint), `mypy --strict` (types), `pytest` (tests),
  GitHub Actions CI, Dockerfile

## Architecture

```
 Browser (static HTML/JS)
        │  multipart upload / JSON
        ▼
 FastAPI app (app/main.py, app/routes.py)
        │
        ├── app/parsing.py      — .txt/.md/.pdf → plain text (pypdf)
        │
        ├── app/extraction.py   — checks evidence quotes against the document
        │
        ├── app/analyzer.py     — DocumentAnalyzer and FieldExtractor protocols
        │        │
        │        └── ClaudeAnalyzer ──► Anthropic SDK ──► Claude API
        │             (prompt, JSON parsing, retries/backoff, error mapping)
        │
        └── app/storage.py      — SQLite persistence (history)
```

Request flow for `POST /api/analyze`:

1. The route validates the upload (extension, file size), extracts text, and
   enforces a document-length cap.
2. The text is handed to the `DocumentAnalyzer` — in production a
   `ClaudeAnalyzer`, in tests a fake. The analyzer builds a prompt that
   demands a strict JSON object, calls Claude, and validates the reply against
   the `AnalysisResult` Pydantic model.
3. The validated result is written to SQLite and returned to the client.

## Getting started

Requires **Python 3.11+**.

```bash
git clone https://github.com/Mahrat22/ai-doc-insights.git
cd ai-doc-insights

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -e ".[dev]"
```

### Get an Anthropic API key

1. Sign up at [platform.claude.com](https://platform.claude.com/).
2. Create an API key under **Settings → API keys**.
3. Set it as an environment variable (see `.env.example`):

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...

# Windows (PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

The key is only ever read from the environment by the Anthropic SDK — it is
never stored or logged by this application.

### Run the server

```bash
uvicorn app.main:create_app --factory --reload
```

Open <http://127.0.0.1:8000> for the UI, or <http://127.0.0.1:8000/docs> for
the interactive OpenAPI docs.

### Run with Docker

```bash
docker build -t ai-doc-insights .
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... ai-doc-insights
```

## API

| Method   | Path                     | Description                                        |
| -------- | ------------------------ | -------------------------------------------------- |
| `POST`   | `/api/analyze`           | Multipart upload (`file`); returns the analysis    |
| `POST`   | `/api/extract`           | Multipart upload (`file`, `fields`); returns checked fields |
| `GET`    | `/api/history`           | List past analyses (newest first, light summaries) |
| `GET`    | `/api/history/{id}`      | Full stored analysis                               |
| `DELETE` | `/api/history/{id}`      | Delete a stored analysis                           |
| `GET`    | `/api/health`            | Liveness probe                                     |

Example:

```bash
curl -F "file=@meeting-notes.txt" http://127.0.0.1:8000/api/analyze
```

```json
{
  "id": "0f9b2f6a…",
  "filename": "meeting-notes.txt",
  "created_at": "2026-07-19T10:12:03Z",
  "char_count": 4812,
  "result": {
    "summary": "…",
    "key_points": ["…"],
    "sentiment": "positive",
    "tone": "informal and optimistic",
    "action_items": ["Schedule the follow-up review."]
  }
}
```

Error mapping: `415` unsupported file type · `413` file/document too large ·
`422` unparseable/empty document or invalid field spec · `429` upstream rate limit · `502` bad model
response · `503` analyzer unavailable/not configured.

### Extracting specific fields

`POST /api/extract` takes a document and a JSON list of 1–30 fields, each with a
`name` and a plain-language `description`:

```bash
curl -F "file=@visit.txt" \
     -F 'fields=[{"name": "diagnosis", "description": "Main diagnosis"},
                 {"name": "allergies", "description": "Known allergies"}]' \
     http://127.0.0.1:8000/api/extract
```

```json
{
  "filename": "visit.txt",
  "char_count": 612,
  "fields": [
    {
      "name": "diagnosis",
      "value": "Essential hypertension",
      "evidence": "Assessment: Essential hypertension",
      "status": "verified"
    },
    { "name": "allergies", "value": null, "evidence": null, "status": "unverified" }
  ]
}
```

**How verification works.** The model must back every value with a quote copied
from the document. Code, not the model, then searches for that quote in the
extracted text, ignoring case and whitespace. If the quote is there, the field is
`verified`. A value with a missing or invented quote is still returned, but marked
`unverified` so a person can review it. A quote may not cut a word or number in
half, so `5 mg` does not match `25 mg`. A `null` value is always `unverified`: no
quote can prove that something is absent.

**What it does not prove.**

- `verified` means the quote exists, not that the value was read correctly from
  it. A model can quote a real sentence and still pick the wrong number.
- Scanned PDFs contain images, not text. There is no OCR, so a fully scanned PDF
  is rejected with `422`.

Extraction results are not saved to the history.

## Screenshot

> _Screenshot of the upload UI and analysis cards goes here._

## Testing

The test suite needs **no API key and no network** — the Claude integration is
tested against fake SDK clients, and API tests inject a fake analyzer.

```bash
pytest          # tests
ruff check .    # lint
mypy            # strict type check (app/)
```

### Extraction eval

`eval/` holds three short, fictional clinic-style reports with expected answers,
including a hair transplant consultation. Each contains traps, such as an earlier
graft count next to the planned one, or a medicine the patient has stopped taking.
The script runs the same code as `/api/extract` against the real API and prints
the accuracy per field and the share of returned values that were verified:

```bash
python eval/run_eval.py
```

It needs `ANTHROPIC_API_KEY` (without it, it only prints instructions), makes one
call per report plus any retries, and is not part of CI. Three reports are enough
to catch an obvious regression, not to estimate real-world accuracy.

### What the tests cover

Covered: request validation (bad file type, oversized file, empty/corrupt
documents), text extraction (UTF-8/Latin-1 text, real generated PDFs), the
Claude wrapper (JSON/schema validation and the corrective retry, refusal and
truncation handling, retry and backoff behavior for 429/5xx/connection errors,
fail-fast on 4xx), quote verification including invented quotes, SQLite
persistence, and every API endpoint's success and failure paths.

## Why this design

- **An interface in front of the LLM.** `DocumentAnalyzer` is a `Protocol`;
  routes depend on it, not on the Anthropic SDK. That makes the LLM boundary
  trivially mockable (tests pass a fake via the `create_app` factory), keeps
  vendor code in one module, and would let a second provider be added without
  touching the web layer.
- **Validate the model's output, don't trust it.** LLM output is treated like
  any other untrusted input: parsed as JSON and validated against a Pydantic
  schema. A malformed reply gets one retry that shows the model the exact error;
  if that fails too, it becomes a clean `502`, never a corrupted database row.
- **Typed error hierarchy at the boundary.** SDK exceptions are translated into
  a small set of domain errors (`RateLimit`, `Unavailable`, `Response`,
  `Configuration`), so HTTP mapping lives in one place and retry policy
  (backoff + jitter for transient failures, fail-fast for 4xx) is explicit and
  unit-tested.
- **FastAPI** for native async uploads, first-class Pydantic v2 integration,
  dependency injection, and free OpenAPI docs.
- **SQLite + stdlib `sqlite3`** because history is a lightweight, single-node
  concern — no ORM needed; the store is a small, fully tested class that could
  be swapped for Postgres behind the same interface.
- **App factory, no import side effects.** `create_app()` (run via uvicorn's
  `--factory` mode) means importing the module never creates database files or
  API clients — which is exactly what tests want.

## License

[MIT](LICENSE)
