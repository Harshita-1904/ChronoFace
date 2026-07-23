from __future__ import annotations

import os
from uuid import uuid4

import chromadb
import numpy as np

from chronoface.config import get_config
from chronoface.core.exceptions import VectorStoreError

_store: VectorStore | None = None


class VectorStore:
    def __init__(self) -> None:
        config = get_config()
        os.makedirs(config.chroma_persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=config.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=config.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def insert(self, vector: np.ndarray, metadata: dict) -> str:
        vector_id = uuid4().hex
        self._collection.add(
            ids=[vector_id],
            embeddings=[vector.tolist()],
            metadatas=[metadata],
        )
        return vector_id

    def search(self, vector: np.ndarray, top_k: int = 10) -> list[dict]:
        results = self._collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(top_k, self._collection.count()) or 1,
            include=["metadatas", "distances"],
        )
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        matches = []
        for vid, dist, meta in zip(ids, distances, metadatas):
            matches.append(
                {
                    "vector_id": vid,
                    "distance": float(dist),
                    "metadata": meta,
                }
            )
        return matches

    def delete(self, vector_id: str) -> None:
        self._collection.delete(ids=[vector_id])

    def count(self) -> int:
        return self._collection.count()

    def get_by_id(self, vector_id: str) -> dict | None:
        results = self._collection.get(ids=[vector_id], include=["metadatas"])
        if not results["ids"]:
            return None
        return {
            "vector_id": results["ids"][0],
            "metadata": results["metadatas"][0],
        }


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
