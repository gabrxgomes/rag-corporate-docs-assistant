"""Testa a busca por similaridade no vector store com uma pergunta de exemplo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings.embedder import Embedder
from retrieval.vector_store import VectorStore


def main(question: str, n_results: int = 3) -> None:
    embedder = Embedder()
    query_embedding = embedder.embed_one(question)

    store = VectorStore()
    hits = store.query(query_embedding, n_results=n_results)

    print(f"Pergunta: {question}\n")
    for hit in hits:
        preview = hit["text"][:200].replace("\n", " ")
        print(f"[{hit['chunk_id']}] distance={hit['distance']:.4f} (doc={hit['metadata']['doc_id']})")
        print(f"  {preview}...\n")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Quantos dias de férias eu tenho direito por ano?"
    main(question)
