"""Tests for the SQLite analysis store."""

from __future__ import annotations

from app.storage import AnalysisStore
from tests.conftest import SAMPLE_RESULT


class TestAnalysisStore:
    def test_save_and_get_roundtrip(self, store: AnalysisStore):
        record = store.save(filename="report.pdf", char_count=1234, result=SAMPLE_RESULT)

        fetched = store.get(record.id)
        assert fetched is not None
        assert fetched.id == record.id
        assert fetched.filename == "report.pdf"
        assert fetched.char_count == 1234
        assert fetched.result == SAMPLE_RESULT
        assert fetched.created_at == record.created_at

    def test_get_unknown_id(self, store: AnalysisStore):
        assert store.get("does-not-exist") is None

    def test_list_newest_first(self, store: AnalysisStore):
        first = store.save(filename="a.txt", char_count=1, result=SAMPLE_RESULT)
        second = store.save(filename="b.txt", char_count=2, result=SAMPLE_RESULT)

        summaries = store.list_summaries()
        ids = [s.id for s in summaries]
        assert set(ids) == {first.id, second.id}
        assert summaries[0].created_at >= summaries[1].created_at

    def test_list_respects_limit(self, store: AnalysisStore):
        for i in range(5):
            store.save(filename=f"doc{i}.txt", char_count=i, result=SAMPLE_RESULT)
        assert len(store.list_summaries(limit=3)) == 3

    def test_summary_projection(self, store: AnalysisStore):
        store.save(filename="doc.txt", char_count=10, result=SAMPLE_RESULT)
        summary = store.list_summaries()[0]
        assert summary.summary == SAMPLE_RESULT.summary
        assert summary.sentiment == SAMPLE_RESULT.sentiment

    def test_delete(self, store: AnalysisStore):
        record = store.save(filename="doc.txt", char_count=10, result=SAMPLE_RESULT)
        assert store.delete(record.id) is True
        assert store.get(record.id) is None
        assert store.delete(record.id) is False

    def test_persistence_across_instances(self, store: AnalysisStore, test_settings):
        record = store.save(filename="doc.txt", char_count=10, result=SAMPLE_RESULT)
        reopened = AnalysisStore(test_settings.db_path)
        fetched = reopened.get(record.id)
        assert fetched is not None
        assert fetched.result == SAMPLE_RESULT
