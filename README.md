# RAG Corporate Docs Assistant

Pipeline de RAG (Retrieval-Augmented Generation) sobre documentos corporativos (políticas internas, FAQ de RH, código de conduta), com geração via LLM local e guardrails de segurança.

## Arquitetura

```
PDF/Markdown -> ingestão -> chunking -> embeddings (cache local) -> vector store (Chroma)
                                                                          |
pergunta -> guardrails -> embedding -> busca por similaridade -> chunks relevantes
                                                                          |
                                     prompt (contexto + pergunta) -> LLM local (Ollama)
                                                                          |
                                                          resposta + fontes + métricas
```

## Stack

- **Ingestão**: `pypdf` (PDF) + Markdown/texto puro
- **Embeddings**: `sentence-transformers` (modelo multilíngue, gerados localmente, com cache em disco)
- **Vector store**: `chromadb` (local, persistente)
- **Geração**: LLM local via [Ollama](https://ollama.com) (`llama3.2:3b`) — sem custo de API e sem dados saindo da máquina
- **API**: `FastAPI`

## Guardrails implementados

- Validação de input (tamanho mínimo/máximo)
- Filtro heurístico de prompt injection
- System prompt restritivo (responde só com base no contexto recuperado)
- Rate limiting (janela deslizante, em memória)

## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

brew install ollama
brew services start ollama
ollama pull llama3.2:3b

python3 scripts/build_index.py   # indexa os documentos de data/sample_docs/
uvicorn api.main:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quantos dias de férias eu tenho direito por ano?"}'
```

## Estrutura

```
ingestion/   # carrega e divide documentos em chunks
embeddings/  # gera embeddings localmente, com cache
retrieval/   # vector store (Chroma)
api/         # guardrails, cliente LLM e servidor FastAPI
scripts/     # CLIs para rodar cada etapa do pipeline isoladamente
data/        # documentos de exemplo
```

## Limitações conhecidas

Projeto pessoal de validação técnica, não testado em produção/escala. Retrieval com chunks pequenos pode não trazer o trecho mais relevante como primeiro resultado em perguntas indiretas; rate limiter é em memória (não compartilhado entre processos).
