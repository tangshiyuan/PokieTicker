import json

from backend.ai import BatchResult, BatchStatus, get_layer_model, get_provider, register_provider
from backend.config import settings
from backend.database import ensure_schema, get_conn
from backend.pipeline.layer1 import parse_layer1_json, save_layer1_response
from backend import batch_collect


class FakeProvider:
    name = "fake"

    def generate_text(self, prompt: str, *, model: str, max_tokens: int) -> str:
        return "[]"

    def submit_batch(self, requests, *, model: str) -> str:
        return "fake-batch"

    def get_batch_status(self, batch_id: str) -> BatchStatus:
        return BatchStatus(batch_id=batch_id, status="ended", request_counts={"succeeded": 1})

    def iter_batch_results(self, batch_id: str):
        yield BatchResult(
            custom_id="AAPL_00000",
            text='[{"i":0,"r":"y","s":"+","e":"earnings beat","u":"profit growth","d":""}]',
        )


def test_registry_selects_registered_provider(monkeypatch):
    register_provider("fake", lambda: FakeProvider())
    monkeypatch.setattr(settings, "ai_provider", "fake")

    assert get_provider().name == "fake"


def test_layer_model_defaults_and_overrides(monkeypatch):
    monkeypatch.setattr(settings, "ai_provider", "openai")
    monkeypatch.setattr(settings, "ai_layer1_model", "")
    monkeypatch.setattr(settings, "ai_layer2_model", "custom-layer2")

    assert get_layer_model("layer1") == "gpt-5.4-mini"
    assert get_layer_model("layer2") == "custom-layer2"


def test_default_provider_is_gemini():
    assert settings.ai_provider == "gemini"
    assert get_layer_model("layer1") == "gemini-2.5-flash"


def test_parse_layer1_json_accepts_text_wrapped_json():
    parsed = parse_layer1_json('Here you go:\n[{"i":0,"r":"n","s":"0","e":"","u":"","d":""}]')

    assert parsed == [{"i": 0, "r": "n", "s": "0", "e": "", "u": "", "d": ""}]


def test_save_layer1_response_persists_expected_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_path", str(tmp_path / "pokieticker.db"))
    ensure_schema()
    conn = get_conn()

    stats = save_layer1_response(
        conn,
        "AAPL",
        ["article-1"],
        '[{"i":0,"r":"y","s":"-","e":"weak demand","u":"","d":"sales pressure"}]',
    )
    conn.commit()
    row = conn.execute("SELECT * FROM layer1_results WHERE news_id = ?", ("article-1",)).fetchone()
    conn.close()

    assert stats == {"processed": 1, "relevant": 1, "irrelevant": 0, "errors": 0}
    assert row["symbol"] == "AAPL"
    assert row["relevance"] == "relevant"
    assert row["sentiment"] == "negative"
    assert row["reason_decrease"] == "sales pressure"


def test_batch_collect_uses_job_provider_and_request_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_path", str(tmp_path / "pokieticker.db"))
    register_provider("fakebatch", lambda: FakeProvider())
    ensure_schema()

    conn = get_conn()
    conn.execute(
        """INSERT INTO batch_jobs
           (batch_id, symbol, status, provider, model, total, created_at)
           VALUES (?, ?, ?, ?, ?, ?, datetime('now'))""",
        ("batch-1", "multi", "ended", "fakebatch", "fake-model", 1),
    )
    conn.execute(
        """INSERT INTO batch_request_map (batch_id, custom_id, symbol, article_ids)
           VALUES (?, ?, ?, ?)""",
        ("batch-1", "AAPL_00000", "AAPL", json.dumps(["article-1"])),
    )
    conn.commit()
    conn.close()

    stats = batch_collect.collect_results("batch-1")

    conn = get_conn()
    row = conn.execute("SELECT * FROM layer1_results WHERE news_id = ?", ("article-1",)).fetchone()
    job = conn.execute("SELECT * FROM batch_jobs WHERE batch_id = ?", ("batch-1",)).fetchone()
    conn.close()

    assert stats == {"processed": 1, "relevant": 1, "irrelevant": 0, "errors": 0}
    assert row["key_discussion"] == "earnings beat"
    assert job["status"] == "collected"
    assert job["completed"] == 1
