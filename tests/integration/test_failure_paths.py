from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError
from typer.testing import CliRunner

from grounded_rag import cli
from grounded_rag.domain.documents import DocumentStatus
from grounded_rag.errors import LLMError, LLMTimeoutError, VectorStoreError
from tests.fakes import PurposeClient
from tests.integration.api_harness import api_harness

pytestmark = pytest.mark.db

SUFFICIENT = {"sufficient": True, "reason": "found", "missing": ""}
OPEN = "This Agreement shall be governed by the laws of the State of Delaware."
QUESTION = {"question": "Which law governs the Supply Agreement?"}


async def seeded(api):
    headers = await api.create_key("legal-analyst", {"legal"})
    await api.ingest("Supply Agreement", f"13. Governing Law\n\n{OPEN}", {"legal"})
    return headers


async def test_a_vector_store_outage_becomes_a_502_without_provider_detail(api) -> None:
    headers = await seeded(api)

    async def down(*args, **kwargs):
        raise VectorStoreError("Pinecone returned 503: host idx-7.svc.internal")

    api.vectors.query = down  # type: ignore[method-assign]

    response = await api.client.post("/v1/query", json=QUESTION, headers=headers)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "vector_store_error"
    assert "idx-7" not in response.text


async def test_an_embedding_timeout_becomes_a_504(api) -> None:
    headers = await seeded(api)

    async def slow(texts):
        raise LLMTimeoutError("OpenAI request to /embeddings timed out.")

    api.embedder.embed = slow  # type: ignore[method-assign]

    response = await api.client.post("/v1/query", json=QUESTION, headers=headers)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "llm_timeout"


async def test_a_model_reply_that_is_not_valid_json_becomes_a_502(api) -> None:
    headers = await seeded(api)
    api.chat.replies.update(grade=["this is not json"])

    response = await api.client.post("/v1/query", json=QUESTION, headers=headers)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_invalid_output"


async def test_a_reranker_failure_is_not_silently_ignored(
    migrated_database_url, engine, tmp_path: Path
) -> None:
    def broken(request):
        raise LLMError("OpenAI returned 500")

    chat = PurposeClient(rerank=[broken])
    async with api_harness(migrated_database_url, tmp_path, chat, rerank_enabled=True) as api:
        headers = await seeded(api)
        await api.ingest("Payment Terms", "Fees are payable within thirty days.", {"legal"})

        response = await api.client.post("/v1/query", json=QUESTION, headers=headers)

    assert response.status_code == 502


async def test_a_database_outage_becomes_a_503(api) -> None:
    headers = await seeded(api)

    class DownSessions:
        def __call__(self):
            raise OperationalError("SELECT 1", {}, ConnectionError("connection refused"))

    api.container.sessions = DownSessions()  # type: ignore[assignment]
    api.container.api_keys._sessions = api.container.sessions  # type: ignore[assignment]

    response = await api.client.get("/v1/documents", headers=headers)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "dependency_unavailable"
    assert "connection refused" not in response.text


async def test_a_request_that_exhausts_its_budget_abstains_instead_of_failing(
    migrated_database_url, engine, tmp_path: Path
) -> None:
    chat = PurposeClient(grade=[SUFFICIENT])
    async with api_harness(migrated_database_url, tmp_path, chat, request_token_budget=100) as api:
        headers = await seeded(api)

        response = await api.client.post("/v1/query", json=QUESTION, headers=headers)

    body = response.json()
    assert response.status_code == 200
    assert body["abstained"] is True
    assert body["abstain_reason"] == "budget_exceeded"
    assert chat.purposes == ["grade"]


async def test_a_failed_embedding_during_ingestion_leaves_a_document_that_resumes(api) -> None:
    path = api.workdir / "contract.txt"
    path.write_text(f"Preamble.\n\n{OPEN}", encoding="utf-8")
    real_embed = api.embedder.embed
    calls = {"n": 0}

    async def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMError("OpenAI returned 500")
        return await real_embed(texts)

    api.container.ingestion._embedder = type("Flaky", (), {"embed": staticmethod(flaky)})()

    with pytest.raises(LLMError):
        await api.container.ingestion.ingest(path, roles=frozenset({"legal"}), corpus="default")
    pending = await api.container.documents.list_by_source("default", path.as_posix())
    assert [d.status for d in pending] == [DocumentStatus.PENDING]

    result = await api.container.ingestion.ingest(
        path, roles=frozenset({"legal"}), corpus="default"
    )

    assert result.outcome == "resumed"
    assert await api.vectors.count("default") == result.chunk_count


def test_the_ingest_command_reports_provider_failures_with_a_code_and_exit_status(
    migrated_database_url, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from contextlib import asynccontextmanager

    from grounded_rag.container import open_container

    class FailingEmbedder:
        async def embed(self, texts):
            raise LLMError("OpenAI returned 500: upstream detail")

    @asynccontextmanager
    async def failing_container(settings):
        from tests.fakes import InMemoryVectorStore

        async with open_container(
            settings,
            embedder=FailingEmbedder(),
            vectors=InMemoryVectorStore(),
            chat=PurposeClient(),
        ) as container:
            yield container

    monkeypatch.setattr(cli, "open_container", failing_container)
    monkeypatch.setenv("DATABASE_URL", migrated_database_url)
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    document = tmp_path / "doc.txt"
    document.write_text("Some text to ingest.", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["ingest", str(document), "--roles", "legal"])

    assert result.exit_code == 1
    assert "error [llm_error]" in result.output
