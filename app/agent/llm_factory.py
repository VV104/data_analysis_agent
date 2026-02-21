"""LLM factory with fallback chain support."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings

logger = logging.getLogger(__name__)


class LLMFactory:
    """Creates LLM instances with primary and fallback configurations."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def get_primary_llm(self, **kwargs: Any) -> ChatOpenAI:
        """Primary LLM: GPT-4o with full capabilities."""
        return ChatOpenAI(
            model=self.settings.openai_model,
            temperature=self.settings.openai_temperature,
            max_tokens=self.settings.openai_max_tokens,
            timeout=self.settings.openai_timeout,
            api_key=self.settings.openai_api_key or "sk-placeholder",
            **kwargs,
        )

    def get_fallback_llm(self, **kwargs: Any) -> ChatOpenAI:
        """Fallback LLM: GPT-4o-mini, cheaper and faster."""
        return ChatOpenAI(
            model=self.settings.fallback_model,
            temperature=self.settings.fallback_temperature,
            max_tokens=self.settings.fallback_max_tokens,
            timeout=self.settings.openai_timeout,
            api_key=self.settings.openai_api_key or "sk-placeholder",
            **kwargs,
        )

    def get_llm_with_fallback(self, **kwargs: Any) -> BaseChatModel:
        """Returns primary LLM with fallback chain using LangChain's with_fallbacks."""
        primary = self.get_primary_llm(**kwargs)
        fallback = self.get_fallback_llm(**kwargs)
        # LangChain fallback chain: if primary fails, use fallback
        return primary.with_fallbacks([fallback])

    def get_embeddings(self) -> OpenAIEmbeddings:
        """Returns OpenAI embeddings model."""
        return OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key or "sk-placeholder",
        )


_factory: LLMFactory | None = None


def get_llm_factory() -> LLMFactory:
    global _factory
    if _factory is None:
        _factory = LLMFactory()
    return _factory
