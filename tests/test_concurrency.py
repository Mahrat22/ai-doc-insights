"""The API must keep serving other requests while an analysis is running."""

from __future__ import annotations

import asyncio
import threading

import httpx

from app.config import Settings
from app.main import create_app
from app.schemas import AnalysisResult
from tests.conftest import SAMPLE_RESULT


class SlowAnalyzer:
    """Blocks its thread until released, like a slow synchronous SDK call."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.was_released = False

    def analyze(self, text: str, filename: str) -> AnalysisResult:
        self.started.set()
        # The timeout only matters on failure: a blocked event loop can never
        # serve the request that releases us, so give up instead of hanging.
        self.was_released = self.release.wait(timeout=3)
        return SAMPLE_RESULT


def test_slow_analysis_does_not_block_other_requests(test_settings: Settings):
    analyzer = SlowAnalyzer()
    transport = httpx.ASGITransport(app=create_app(test_settings, analyzer=analyzer))

    async def scenario() -> tuple[httpx.Response, httpx.Response]:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            analysis = asyncio.create_task(
                client.post("/api/analyze", files={"file": ("a.txt", b"content", "text/plain")})
            )
            await asyncio.to_thread(analyzer.started.wait, 3)
            health = await client.get("/api/health")  # served while analyze() is blocked
            analyzer.release.set()
            return health, await analysis

    health, analysis = asyncio.run(scenario())

    assert health.status_code == 200
    assert analysis.status_code == 201
    assert analyzer.was_released, "the event loop was blocked while analyze() ran"
