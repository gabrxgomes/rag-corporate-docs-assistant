"""Cliente para o LLM local (Ollama), usado na etapa de geração do RAG.
Roda 100% local — nenhum dado sai da máquina, sem custo de API."""

from __future__ import annotations

import time
from dataclasses import dataclass

import ollama

DEFAULT_MODEL = "llama3.2:3b"


@dataclass
class GenerationResult:
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        t0 = time.perf_counter()
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        latency = time.perf_counter() - t0

        return GenerationResult(
            answer=response["message"]["content"],
            model=self.model,
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
            latency_seconds=latency,
        )
