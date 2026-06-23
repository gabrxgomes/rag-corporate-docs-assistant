"""Pipeline completo: carrega documentos, faz chunking, gera embeddings (com
cache) e indexa tudo no vector store local."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings.embedder import Embedder
from ingestion.chunker import chunk_documents
from ingestion.loader import load_documents
from retrieval.vector_store import VectorStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def main(chunk_size: int = 500, overlap: int = 50) -> None:
    documents = load_documents(DATA_DIR)
    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    print(f"{len(documents)} documentos -> {len(chunks)} chunks (chunk_size={chunk_size}, overlap={overlap})")

    embedder = Embedder()
    t0 = time.perf_counter()
    vectors = embedder.embed([c.text for c in chunks])
    elapsed = time.perf_counter() - t0
    print(
        f"Embeddings gerados em {elapsed:.2f}s "
        f"(cache hits={embedder.cache_hits}, misses={embedder.cache_misses})"
    )

    store = VectorStore()
    store.add_chunks(chunks, vectors)
    print(f"Indexados no vector store. Total na coleção: {store.count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    main(chunk_size=args.chunk_size, overlap=args.overlap)
