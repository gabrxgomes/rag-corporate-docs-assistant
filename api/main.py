"""API REST que expõe o pipeline de RAG: recupera contexto relevante dos
documentos corporativos indexados e gera uma resposta com um LLM local
(Ollama), sob guardrails de validação, anti-prompt-injection e rate limiting."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from api.guardrails import (
    SYSTEM_PROMPT,
    InputValidationError,
    RateLimiter,
    detect_prompt_injection,
    validate_question,
)
from api.llm_client import LLMClient
from embeddings.embedder import Embedder
from retrieval.vector_store import VectorStore

app = FastAPI(title="RAG Corporate Docs Assistant")

_embedder = Embedder()
_store = VectorStore()
_llm = LLMClient()
_rate_limiter = RateLimiter(max_requests=10, window_seconds=60.0)


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    distance: float


class Metrics(BaseModel):
    retrieval_latency_seconds: float
    generation_latency_seconds: float
    prompt_tokens: int
    completion_tokens: int


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    metrics: Metrics


def _build_context(hits: list[dict]) -> str:
    parts = [f"[Fonte: {hit['metadata']['doc_id']}]\n{hit['text']}" for hit in hits]
    return "\n\n---\n\n".join(parts)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents_indexed": _store.count()}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    client_id = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client_id):
        raise HTTPException(
            status_code=429,
            detail="Limite de requisições excedido. Tente novamente em breve.",
        )

    try:
        question = validate_question(payload.question)
    except InputValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if detect_prompt_injection(question):
        raise HTTPException(
            status_code=400,
            detail="A pergunta contém instruções não permitidas e foi bloqueada pelos guardrails.",
        )

    t0 = time.perf_counter()
    query_embedding = _embedder.embed_one(question)
    hits = _store.query(query_embedding, n_results=payload.top_k)
    retrieval_latency = time.perf_counter() - t0

    context = _build_context(hits)
    user_prompt = f"Contexto:\n{context}\n\nPergunta: {question}"
    result = _llm.generate(SYSTEM_PROMPT, user_prompt)

    return AskResponse(
        answer=result.answer,
        sources=[
            Source(chunk_id=h["chunk_id"], doc_id=h["metadata"]["doc_id"], distance=h["distance"])
            for h in hits
        ],
        metrics=Metrics(
            retrieval_latency_seconds=retrieval_latency,
            generation_latency_seconds=result.latency_seconds,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        ),
    )
