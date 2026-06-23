"""Divide documentos em chunks de tamanho configurável, com overlap entre eles."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.loader import Document

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    chunk_index: int
    text: str


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]


def _split_oversized_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Janela deslizante por caracteres para parágrafos maiores que chunk_size."""
    step = max(chunk_size - overlap, 1)
    pieces = []
    for start in range(0, len(paragraph), step):
        piece = paragraph[start : start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(paragraph):
            break
    return pieces


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Agrupa parágrafos em chunks de até `chunk_size` caracteres, repetindo
    as últimas `overlap` caracteres no início do chunk seguinte para preservar
    contexto entre fronteiras."""
    if overlap >= chunk_size:
        raise ValueError("overlap deve ser menor que chunk_size")

    paragraphs = _split_paragraphs(text)
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_paragraph(paragraph, chunk_size, overlap))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = current[-overlap:].strip() + "\n\n" + paragraph if overlap else paragraph

    if current:
        chunks.append(current)

    return chunks


def chunk_document(document: Document, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    pieces = chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}::{i}",
            doc_id=document.doc_id,
            source_path=document.source_path,
            chunk_index=i,
            text=piece,
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_documents(
    documents: list[Document], chunk_size: int = 500, overlap: int = 50
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks
