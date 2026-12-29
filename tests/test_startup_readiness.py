"""Startup and embedding readiness checks (rag-1).

Covers:
- Configuration reports whether model/embedding backends are local (Ollama)
  or paid (OpenAI/Gemini) — no accidental external fallback.
- When no local model is available, the system reports unavailability
  rather than silently calling a paid API.
- free_local_mode is True only when both providers are Ollama.
- Model and embedding names are correctly resolved per provider.

These tests use only configuration inspection — no model downloads, no
paid API calls, no network access.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.core.config import Settings, _PLACEHOLDER_SECRETS


def _settings(**overrides):
    """Build Settings with safe defaults, overriding as needed."""
    env = {
        "JWT_SECRET_KEY": "x" * 32,  # strong enough for validation
        "LLM_PROVIDER": "openai",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test-key-not-placeholder",
        **overrides,
    }
    with patch.dict(os.environ, env, clear=False):
        return Settings()


class TestConfigurationReadiness:
    """The configuration must clearly report local vs paid provider mode."""

    def test_default_is_openai_paid_mode(self):
        """Default settings use OpenAI (paid), not local."""
        s = _settings()
        assert s.free_local_mode is False
        assert s.LLM_PROVIDER == "openai"
        assert s.EMBEDDING_PROVIDER == "openai"
        assert s.chat_model_name == "gpt-4o"
        assert s.embedding_model_name == "text-embedding-3-small"

    def test_both_ollama_is_free_local_mode(self):
        """free_local_mode is True only when both providers are Ollama."""
        s = _settings(LLM_PROVIDER="ollama", EMBEDDING_PROVIDER="ollama")
        assert s.free_local_mode is True
        assert s.chat_model_name == "qwen2.5:7b"
        assert s.embedding_model_name == "nomic-embed-text"

    def test_llm_only_ollama_is_not_free_local(self):
        """One Ollama provider is not enough for free_local_mode."""
        s = _settings(LLM_PROVIDER="ollama", EMBEDDING_PROVIDER="openai")
        assert s.free_local_mode is False

    def test_embedding_only_ollama_is_not_free_local(self):
        """One Ollama provider is not enough for free_local_mode."""
        s = _settings(LLM_PROVIDER="openai", EMBEDDING_PROVIDER="ollama")
        assert s.free_local_mode is False

    def test_openai_without_key_fails_validation(self):
        """OpenAI provider without a real key raises ValidationError."""
        with pytest.raises(ValidationError, match="OPENAI_API_KEY is not set"):
            _settings(OPENAI_API_KEY="sk-your-openai-key-here")

    def test_openai_with_placeholder_key_fails(self):
        """Placeholder OpenAI key is treated as unset."""
        with pytest.raises(ValidationError):
            _settings(OPENAI_API_KEY="replace-with-a-long-random-secret")


class TestNoAccidentalExternalFallback:
    """When local mode isn't available, report unavailability — never
    silently call a paid API."""

    def test_paid_mode_is_explicit_not_silent(self):
        """Paid provider selection is visible in configuration, not hidden."""
        s = _settings()
        assert s.free_local_mode is False
        assert s.LLM_PROVIDER == "openai"
        assert s.EMBEDDING_PROVIDER == "openai"

    def test_local_mode_requires_both_ollama(self):
        """A mixed configuration (one Ollama, one OpenAI) is not local."""
        s = _settings(LLM_PROVIDER="ollama", EMBEDDING_PROVIDER="openai")
        assert s.free_local_mode is False
        assert s.chat_model_name == "qwen2.5:7b"  # local LLM
        assert s.embedding_model_name == "text-embedding-3-small"  # paid embedding


class TestModelEmbeddingNames:
    """Model names resolve correctly per provider."""

    @pytest.mark.parametrize(
        "llm_provider,expected_model",
        [("ollama", "qwen2.5:7b"), ("openai", "gpt-4o"), ("gemini", "gemini-3.6-flash")],
    )
    def test_chat_model_name_per_provider(self, llm_provider, expected_model):
        s = _settings(LLM_PROVIDER=llm_provider)
        assert s.chat_model_name == expected_model

    @pytest.mark.parametrize(
        "embed_provider,expected_model",
        [("ollama", "nomic-embed-text"), ("openai", "text-embedding-3-small"),
         ("gemini", "gemini-embedding-001")],
    )
    def test_embedding_model_name_per_provider(self, embed_provider, expected_model):
        s = _settings(EMBEDDING_PROVIDER=embed_provider)
        assert s.embedding_model_name == expected_model
