"""Carrega documentos PDF e Markdown de um diretório, retornando texto bruto + metadados."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Document:
    doc_id: str
    source_path: str
    text: str


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _load_pdf(path)
    elif suffix in {".md", ".markdown", ".txt"}:
        text = _load_text(path)
    else:
        raise ValueError(f"Extensão não suportada: {suffix}")

    text = text.strip()
    if not text:
        raise ValueError(f"Documento vazio após extração: {path}")

    return Document(doc_id=path.stem, source_path=str(path), text=text)


def load_documents(directory: str | Path) -> list[Document]:
    directory = Path(directory)
    paths = sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    documents: list[Document] = []
    for path in paths:
        try:
            documents.append(load_document(path))
        except ValueError as exc:
            print(f"Aviso: ignorando {path} ({exc})")

    return documents
