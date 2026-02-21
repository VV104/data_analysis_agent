"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Data Analysis Agent"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # LLM Configuration
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"
    openai_temperature: float = 0.0
    openai_max_tokens: int = 4096
    openai_timeout: int = 60

    # Fallback LLM
    fallback_model: str = "gpt-4o-mini"
    fallback_temperature: float = 0.0
    fallback_max_tokens: int = 2048

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    qdrant_collection_name: str = "data_analysis_docs"
    qdrant_vector_size: int = 1536  # OpenAI text-embedding-ada-002

    # Embedding model
    embedding_model: str = "text-embedding-ada-002"

    # Redis (optional caching)
    redis_url: str = "redis://localhost:6379"
    cache_ttl: int = 3600  # seconds

    # Agent settings
    agent_max_iterations: int = 10
    agent_max_execution_time: float = 120.0
    agent_verbose: bool = True

    # Data upload
    max_file_size_mb: int = 50
    allowed_extensions: list[str] = [".csv", ".xlsx", ".xls", ".json", ".parquet"]

    # Fallback strategy
    fallback_strategy: Literal["retry", "simplify", "cache"] = "retry"
    max_retries: int = 3
    retry_delay: float = 1.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
