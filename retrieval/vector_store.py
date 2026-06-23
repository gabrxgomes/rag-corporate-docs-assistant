"""Vector store local (Chroma) para indexação e busca por similaridade dos chunks."""

from __future__ import annotations

from pathlib import Path

import chromadb

from ingestion.chunker import Chunk

DEFAULT_PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
DEFAULT_COLLECTION_NAME = "corporate_docs"


class VectorStore:
    def __init__(
        self,
        persist_dir: Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "source_path": c.source_path,
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ],
        )

    def query(self, query_embedding: list[float], n_results: int = 4) -> list[dict]:
        result = self.collection.query(query_embeddings=[query_embedding], n_results=n_results)
        hits = []
        for i in range(len(result["ids"][0])):
            hits.append(
                {
                    "chunk_id": result["ids"][0][i],
                    "text": result["documents"][0][i],
                    "metadata": result["metadatas"][0][i],
                    "distance": result["distances"][0][i],
                }
            )
        return hits

    def count(self) -> int:
        return self.collection.count()
