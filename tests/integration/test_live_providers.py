"""Checks against the real OpenAI and Pinecone services.

They cost a few cents and are skipped unless RUN_LIVE=1. They need OPENAI_API_KEY and
PINECONE_API_KEY (and an existing Pinecone index) in the environment or `.env`, and the
last test also needs TEST_DATABASE_URL.
"""

import asyncio
import uuid
from pathlib import Path

import pytest

from grounded_rag.agent.schemas import GradeVerdict
from grounded_rag.config import Settings
from grounded_rag.container import open_container, pinecone_from_settings
from grounded_rag.domain.principal import Principal
from grounded_rag.ingestion.embedder import OpenAIEmbedder
from grounded_rag.llm.client import ChatMessage, OpenAIChatClient, complete_structured
from grounded_rag.llm.openai_http import OpenAIHttp
from grounded_rag.llm.pricing import Pricing
from grounded_rag.vectorstore.base import VectorRecord

pytestmark = pytest.mark.live


@pytest.fixture
def settings() -> Settings:
    loaded = Settings()
    if loaded.openai_api_key is None or loaded.pinecone_api_key is None:
        pytest.skip("OPENAI_API_KEY and PINECONE_API_KEY are required")
    return loaded


def http_for(settings: Settings) -> OpenAIHttp:
    return OpenAIHttp(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


async def test_the_embedding_model_returns_vectors_of_the_configured_dimension(
    settings: Settings,
) -> None:
    http = http_for(settings)
    try:
        embedder = OpenAIEmbedder(
            http,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            pricing=Pricing.from_settings(settings),
        )
        batch = await embedder.embed(["The governing law is Delaware.", "Fees are due in 30 days."])
    finally:
        await http.aclose()

    assert [len(vector) for vector in batch.vectors] == [settings.embedding_dimensions] * 2
    assert batch.usage.embedding_tokens > 0


async def test_the_chat_model_accepts_the_strict_schema_and_returns_a_valid_verdict(
    settings: Settings,
) -> None:
    http = http_for(settings)
    try:
        client = OpenAIChatClient(
            http,
            model=settings.chat_model,
            pricing=Pricing.from_settings(settings),
            temperature=settings.llm_temperature if settings.llm_send_temperature else None,
            default_max_output_tokens=settings.llm_max_output_tokens,
        )
        outcome = await complete_structured(
            client,
            [
                ChatMessage("system", "Decide whether the passage answers the question."),
                ChatMessage(
                    "user",
                    "Question: Which law governs?\n\n"
                    '<passage id="P1">This Agreement is governed by Delaware law.</passage>',
                ),
            ],
            GradeVerdict,
            purpose="grade",
        )
    finally:
        await http.aclose()

    assert outcome.value.sufficient is True
    assert outcome.result.usage.prompt_tokens > 0


async def test_pinecone_filters_by_role_and_deletes(settings: Settings) -> None:
    store = pinecone_from_settings(settings)
    corpus = f"live-test-{uuid.uuid4().hex[:8]}"
    dimension = settings.embedding_dimensions

    def unit(position: int) -> list[float]:
        vector = [0.0] * dimension
        vector[position] = 1.0
        return vector

    records = [
        VectorRecord("live-a-00000", unit(0), "live-a", frozenset({"alpha"}), "Section A"),
        VectorRecord("live-b-00000", unit(1), "live-b", frozenset({"beta"}), None),
    ]
    try:
        await store.upsert(corpus, records)
        for _ in range(30):
            if await store.count(corpus) == 2:
                break
            await asyncio.sleep(2)
        assert await store.count(corpus) == 2

        alpha = await store.query(corpus, unit(0), top_k=5, roles=frozenset({"alpha"}))
        gamma = await store.query(corpus, unit(0), top_k=5, roles=frozenset({"gamma"}))
        both = await store.query(corpus, unit(0), top_k=5, roles=frozenset({"alpha", "beta"}))

        assert [match.id for match in alpha] == ["live-a-00000"]
        assert gamma == []
        assert {match.id for match in both} == {"live-a-00000", "live-b-00000"}
    finally:
        await store.delete(corpus, [record.id for record in records])
        await store.aclose()


@pytest.mark.db
async def test_the_full_stack_answers_from_an_ingested_document_with_a_verified_citation(
    settings: Settings, migrated_database_url: str, engine, tmp_path: Path
) -> None:
    live = settings.model_copy(update={"database_url": migrated_database_url})
    corpus = f"live-test-{uuid.uuid4().hex[:8]}"
    path = tmp_path / "Supply Agreement.txt"
    path.write_text(
        "13. Governing Law\n\nThis Agreement shall be governed by the laws of Delaware.",
        encoding="utf-8",
    )
    async with open_container(live) as container:
        result = await container.ingestion.ingest(path, roles=frozenset({"legal"}), corpus=corpus)
        try:
            for _ in range(30):
                if await container.vectors.count(corpus) >= result.chunk_count:
                    break
                await asyncio.sleep(2)

            answer = await container.answers.answer(
                'Which law governs the "Supply Agreement"?',
                Principal("live-test", frozenset({"legal"})),
                corpus=corpus,
            )
        finally:
            await container.ingestion.delete(result.doc_id)

    assert answer.answer.abstained is False
    assert "Delaware" in answer.answer.text
    assert answer.answer.citations
    assert "Delaware" in answer.answer.citations[0].quote
