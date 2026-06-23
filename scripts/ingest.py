"""CLI para testar o pipeline de ingestão + chunking sobre data/sample_docs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.chunker import chunk_documents
from ingestion.loader import load_documents

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def main(chunk_size: int = 500, overlap: int = 50) -> None:
    documents = load_documents(DATA_DIR)
    print(f"Documentos carregados: {len(documents)}")
    for doc in documents:
        print(f"  - {doc.doc_id} ({len(doc.text)} caracteres)")

    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    print(f"\nChunks gerados (chunk_size={chunk_size}, overlap={overlap}): {len(chunks)}")
    for chunk in chunks[:3]:
        preview = chunk.text[:120].replace("\n", " ")
        print(f"  [{chunk.chunk_id}] ({len(chunk.text)} chars): {preview}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    main(chunk_size=args.chunk_size, overlap=args.overlap)
