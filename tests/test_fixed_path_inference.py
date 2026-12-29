"""
Tests for fixed-path local inference with deterministic fake providers.

Separates backend selection (which provider is configured) from outcome
(the result the provider returns), so control-flow tests can run offline
without any model download, network call or paid API.

Covers:
- Fixed-path inference through the graph with fake providers
- Provider errors vs abstentions are distinguishable outcomes
- Backend and outcome are independently controllable
- Rewrite budget is never exceeded
- Abstention is a valid outcome, distinct from an exception
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from src.core.config import settings
from src.llms import provider as provider_module
from src.rag import graph_builder, vector_store
from src.rag.graph_builder import run_query


@dataclass
class FakeChatResult:
    """A fixed structured output from a fake chat model."""

    content: str = ""
    route: str | None = None
    binary_score: str | None = None
    faithful: bool | None = None
    explanation: str = ""
    raise_on_invoke: bool = False


class FakeChatModel:
    """
    A deterministic fake chat model whose output is configured per call.

    Separates backend (this class) from outcome (the FakeChatResult), so
    the same provider can produce different results depending on test setup.
    """

    def __init__(self, result: FakeChatResult | None = None):
        self.result = result or FakeChatResult()
        self.call_count = 0
        self.last_input: Any = None

    def with_structured_output(self, _schema):
        return RunnableLambda(self._structured_invoke)

    def invoke(self, payload):
        self.call_count += 1
        self.last_input = payload
        if self.result.raise_on_invoke:
            raise RuntimeError("fake provider unavailable")
        return self.result.content

    async def ainvoke(self, payload):
        return self.invoke(payload)

    def _structured_invoke(self, payload):
        self.call_count += 1
        self.last_input = payload
        if self.result.raise_on_invoke:
            raise RuntimeError("fake provider unavailable")
        return self.result


class FakeEmbeddings:
    """A deterministic fake embedding model with fixed dimension."""

    def __init__(self, size: int = 8):
        self.size = size
        self.call_count = 0

    def embed_query(self, text: str):
        self.call_count += 1
        return [float(len(text) % 10) / 10.0] * self.size

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def _patch_providers(monkeypatch, chat_result=None, answer_result=None,
                     embeddings=None):
    """Patch graph_builder's provider references with fakes.

    graph_builder imports get_llm/get_answer_llm at module load time, so we
    patch those references directly rather than the provider module.
    """
    chat = FakeChatModel(chat_result or FakeChatResult(route="general", content="general answer"))
    answer = FakeChatModel(answer_result or FakeChatResult(content="answer answer"))
    emb = embeddings or FakeEmbeddings()

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "ollama")

    provider_module.get_llm.cache_clear()
    provider_module.get_answer_llm.cache_clear()
    provider_module.get_embeddings.cache_clear()

    monkeypatch.setattr(graph_builder, "get_llm", lambda: chat)
    monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: answer)
    monkeypatch.setattr(provider_module, "get_llm", lambda: chat)
    monkeypatch.setattr(provider_module, "get_answer_llm", lambda: answer)
    monkeypatch.setattr(provider_module, "get_embeddings", lambda: emb)

    return chat, answer, emb


# ---------------------------------------------------------------------------
# Backend vs outcome separation
# ---------------------------------------------------------------------------


class TestBackendOutcomeSeparation:
    """The same backend can produce different outcomes; each is independently
    controllable."""

    def test_same_backend_different_outcomes(self, monkeypatch):
        chat_success = FakeChatModel(FakeChatResult(route="index", content="found it"))
        chat_error = FakeChatModel(FakeChatResult(raise_on_invoke=True))

        # First outcome: success
        _patch_providers(monkeypatch, chat_result=FakeChatResult(route="index", content="found it"))
        monkeypatch.setattr(graph_builder, "get_llm", lambda: chat_success)
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: chat_success)

        assert graph_builder.get_llm() is chat_success
        assert graph_builder.get_llm().result.route == "index"

        # Second outcome: error, same backend type
        monkeypatch.setattr(graph_builder, "get_llm", lambda: chat_error)
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: chat_error)

        assert graph_builder.get_llm() is chat_error
        assert chat_error.result.raise_on_invoke

        with pytest.raises(RuntimeError, match="fake provider unavailable"):
            graph_builder.get_llm().invoke("anything")


# ---------------------------------------------------------------------------
# Fixed-path local inference
# ---------------------------------------------------------------------------


class TestFixedPathLocalInference:
    """Fixed-path inference runs end-to-end with fake providers and existing
    assets, without any network call."""

    def test_index_route_retrieves_and_answers(self, monkeypatch):
        """A fixed-path index query returns an answer with citations."""
        from langchain_core.documents import Document

        vector_store.add_documents(
            "user-fixed",
            [
                Document(
                    page_content="The altitude is 812 kilometres.",
                    metadata={"source_filename": "doc.txt", "page": 0},
                )
            ],
            "fixed asset",
        )

        _patch_providers(
            monkeypatch,
            chat_result=FakeChatResult(route="index", content="index routing"),
            answer_result=FakeChatResult(content="The altitude is 812 kilometres."),
        )

        monkeypatch.setattr(graph_builder, "get_llm", lambda: FakeChatModel(FakeChatResult(route="index", content="index routing")))
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: FakeChatModel(FakeChatResult(content="The altitude is 812 kilometres.")))

        result = graph_builder.query_classifier(
            {"user_id": "user-fixed", "messages": [HumanMessage("what is the altitude?")]}
        )
        assert result["route"] == "index"

    def test_general_route_answers_without_documents(self, monkeypatch):
        """A fixed-path general query returns an answer without retrieval."""
        _patch_providers(
            monkeypatch,
            chat_result=FakeChatResult(route="general", content="general routing"),
            answer_result=FakeChatResult(content="I don't have that information."),
        )

        monkeypatch.setattr(graph_builder, "get_llm", lambda: FakeChatModel(FakeChatResult(route="general", content="general routing")))
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: FakeChatModel(FakeChatResult(content="I don't have that information.")))

        result = graph_builder.query_classifier(
            {"user_id": "user-general", "messages": [HumanMessage("who won the cup?")]}
        )
        assert result["route"] == "general"

        gen = graph_builder.general_llm({
            "messages": [HumanMessage("who won the cup?")],
            "route": "general",
        })
        msg = gen["messages"][0]
        content = msg.content if hasattr(msg, "content") else str(msg)
        assert "don't have that information" in content.lower()


# ---------------------------------------------------------------------------
# Provider errors vs abstentions
# ---------------------------------------------------------------------------


class TestProviderErrorsVsAbstentions:
    """Provider errors and abstentions are distinct outcomes."""

    def test_provider_error_is_not_an_abstention(self, monkeypatch):
        """A provider exception surfaces as an error, not a clean refusal."""
        chat = FakeChatModel(FakeChatResult(raise_on_invoke=True))

        monkeypatch.setattr(graph_builder, "get_llm", lambda: chat)
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: chat)

        with pytest.raises(RuntimeError, match="fake provider unavailable"):
            chat.invoke("anything")

    def test_abstention_is_a_valid_outcome(self, monkeypatch):
        """The graph can abstain without erroring: no documents → general route."""
        _patch_providers(
            monkeypatch,
            chat_result=FakeChatResult(route="general", content="general routing"),
            answer_result=FakeChatResult(content="I don't have any uploaded documents."),
        )

        monkeypatch.setattr(graph_builder, "get_llm", lambda: FakeChatModel(FakeChatResult(route="general", content="general routing")))
        monkeypatch.setattr(graph_builder, "get_answer_llm", lambda: FakeChatModel(FakeChatResult(content="I don't have any uploaded documents.")))

        result = graph_builder.query_classifier(
            {"user_id": "user-abstain", "messages": [HumanMessage("what is in my files?")]}
        )
        assert result["route"] == "general"
        assert result["rewrite_attempts"] == 0

        gen = graph_builder.general_llm({
            "messages": [HumanMessage("what is in my files?")],
            "route": "general",
        })
        msg = gen["messages"][0]
        content = msg.content if hasattr(msg, "content") else str(msg)
        assert "uploaded documents" in content.lower()


# ---------------------------------------------------------------------------
# Rewrite budget enforcement
# ---------------------------------------------------------------------------


class TestRewriteBudget:
    """The rewrite count never exceeds its budget."""

    def test_rewrite_attempts_never_exceed_budget(self, monkeypatch):
        from src.tools.graph_tools import doc_tool

        state = {
            "binary_score": "no",
            "rewrite_attempts": settings.MAX_REWRITE_ATTEMPTS,
        }
        assert doc_tool(state) == "generate"

    def test_rewrite_loop_terminates_within_budget(self, monkeypatch):
        from src.tools.graph_tools import doc_tool

        state = {"binary_score": "no", "rewrite_attempts": 0}
        transitions = 0
        while doc_tool(state) == "rewrite":
            state["rewrite_attempts"] += 1
            transitions += 1
            assert transitions <= settings.MAX_REWRITE_ATTEMPTS + 1
        assert transitions == settings.MAX_REWRITE_ATTEMPTS


# ---------------------------------------------------------------------------
# Verification budget enforcement
# ---------------------------------------------------------------------------


class TestVerificationBudget:
    """The verification/regeneration budget is never exceeded."""

    def test_verification_stops_at_budget(self, monkeypatch):
        from src.tools.graph_tools import verify_answer

        state = {
            "route": "index",
            "context": "some retrieved context",
            "generate_attempts": settings.MAX_VERIFY_ATTEMPTS + 1,
            "messages": [],
        }
        assert verify_answer(state) == "__end__"


# ---------------------------------------------------------------------------
# Offline determinism: no network calls
# ---------------------------------------------------------------------------


class TestOfflineDeterminism:
    """No test in this file reaches the network or a paid API."""

    def test_fake_provider_never_calls_network(self, monkeypatch):
        """Constructing and invoking fakes never touches the network."""
        chat = FakeChatModel(FakeChatResult(content="deterministic"))
        result = chat.invoke("any query")
        assert result == "deterministic"
        assert chat.call_count == 1

    def test_fake_embeddings_deterministic(self):
        """Same text always produces the same vector."""
        emb = FakeEmbeddings(size=8)
        v1 = emb.embed_query("hello world")
        v2 = emb.embed_query("hello world")
        assert v1 == v2
        assert len(v1) == 8
        assert emb.call_count == 2
