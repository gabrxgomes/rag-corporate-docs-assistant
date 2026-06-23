"""Gera embeddings localmente com sentence-transformers, com cache em disco
para evitar recomputar o mesmo texto em execuções futuras."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Modelo multilíngue: os documentos corporativos de exemplo estão em PT-BR.
DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".embedding_cache"


class Embedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_hits = 0
        self.cache_misses = 0

    def _cache_path(self, text: str) -> Path:
        key = hashlib.sha256(f"{self.model_name}::{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.npy"

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Retorna um embedding por texto, na mesma ordem da entrada.
        Textos já vistos antes (mesmo hash) são lidos do cache em disco."""
        results: list[np.ndarray | None] = [None] * len(texts)
        pending_idx: list[int] = []
        pending_texts: list[str] = []

        for i, text in enumerate(texts):
            cache_path = self._cache_path(text)
            if cache_path.exists():
                results[i] = np.load(cache_path)
                self.cache_hits += 1
            else:
                pending_idx.append(i)
                pending_texts.append(text)
                self.cache_misses += 1

        if pending_texts:
            computed = self.model.encode(pending_texts, normalize_embeddings=True)
            for idx, text, vector in zip(pending_idx, pending_texts, computed):
                results[idx] = vector
                np.save(self._cache_path(text), vector)

        return [r.tolist() for r in results]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
