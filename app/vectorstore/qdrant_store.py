"""Qdrant vector store integration for contextual knowledge retrieval."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import get_settings

logger = logging.getLogger(__name__)


class QdrantStore:
    """Manages Qdrant collections for storing and retrieving analytical knowledge."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: QdrantClient | None = None
        self._async_client: AsyncQdrantClient | None = None
        self._vector_store: QdrantVectorStore | None = None

    def get_client(self) -> QdrantClient:
        if self._client is None:
            try:
                self._client = QdrantClient(
                    host=self.settings.qdrant_host,
                    port=self.settings.qdrant_port,
                    api_key=self.settings.qdrant_api_key or None,
                    timeout=10,
                )
                logger.info("Qdrant client connected at %s:%d", self.settings.qdrant_host, self.settings.qdrant_port)
            except Exception as e:
                logger.warning("Qdrant unavailable: %s. Using in-memory fallback.", e)
                self._client = QdrantClient(":memory:")
        return self._client

    def ensure_collection(self, collection_name: str | None = None) -> bool:
        """Create collection if it doesn't exist. Returns True on success."""
        collection = collection_name or self.settings.qdrant_collection_name
        client = self.get_client()
        try:
            collections = [c.name for c in client.get_collections().collections]
            if collection not in collections:
                client.create_collection(
                    collection_name=collection,
                    vectors_config=qdrant_models.VectorParams(
                        size=self.settings.qdrant_vector_size,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                    optimizers_config=qdrant_models.OptimizersConfigDiff(
                        indexing_threshold=10_000,
                    ),
                    hnsw_config=qdrant_models.HnswConfigDiff(
                        m=16,
                        ef_construct=100,
                    ),
                )
                logger.info("Created Qdrant collection: %s", collection)
            return True
        except Exception as e:
            logger.error("Failed to ensure collection '%s': %s", collection, e)
            return False

    def get_vector_store(self, embeddings: Any, collection_name: str | None = None) -> QdrantVectorStore:
        """Get or create QdrantVectorStore instance."""
        collection = collection_name or self.settings.qdrant_collection_name
        self.ensure_collection(collection)
        return QdrantVectorStore(
            client=self.get_client(),
            collection_name=collection,
            embedding=embeddings,
        )

    def upsert_documents(
        self,
        documents: list[Document],
        embeddings: Any,
        collection_name: str | None = None,
    ) -> list[str]:
        """Embed and upsert documents into Qdrant. Returns list of document IDs."""
        store = self.get_vector_store(embeddings, collection_name)
        ids = [str(uuid.uuid4()) for _ in documents]
        store.add_documents(documents, ids=ids)
        logger.info("Upserted %d documents into Qdrant", len(documents))
        return ids

    def similarity_search(
        self,
        query: str,
        embeddings: Any,
        collection_name: str | None = None,
        top_k: int = 5,
        score_threshold: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Search for similar documents using cosine similarity."""
        store = self.get_vector_store(embeddings, collection_name)
        try:
            results = store.similarity_search_with_score(query, k=top_k)
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score),
                    "id": doc.metadata.get("id", ""),
                }
                for doc, score in results
                if score >= score_threshold
            ]
        except Exception as e:
            logger.error("Similarity search failed: %s", e)
            return []

    def delete_collection(self, collection_name: str | None = None) -> bool:
        """Delete a collection."""
        collection = collection_name or self.settings.qdrant_collection_name
        try:
            self.get_client().delete_collection(collection)
            logger.info("Deleted collection: %s", collection)
            return True
        except Exception as e:
            logger.error("Failed to delete collection '%s': %s", collection, e)
            return False

    def get_collection_info(self, collection_name: str | None = None) -> dict[str, Any]:
        """Get collection statistics and configuration."""
        collection = collection_name or self.settings.qdrant_collection_name
        try:
            info = self.get_client().get_collection(collection)
            return {
                "name": collection,
                "status": info.status.value if info.status else "unknown",
                "vectors_count": info.vectors_count or 0,
                "indexed_vectors_count": info.indexed_vectors_count or 0,
                "points_count": info.points_count or 0,
                "config": {
                    "vector_size": info.config.params.vectors.size if hasattr(info.config.params.vectors, 'size') else None,
                    "distance": str(info.config.params.vectors.distance) if hasattr(info.config.params.vectors, 'distance') else None,
                },
            }
        except (UnexpectedResponse, Exception) as e:
            logger.error("Failed to get collection info: %s", e)
            return {"name": collection, "error": str(e)}

    def health_check(self) -> bool:
        """Check if Qdrant is reachable."""
        try:
            self.get_client().get_collections()
            return True
        except Exception:
            return False


# Singleton instance
_qdrant_store: QdrantStore | None = None


def get_qdrant_store() -> QdrantStore:
    global _qdrant_store
    if _qdrant_store is None:
        _qdrant_store = QdrantStore()
    return _qdrant_store
