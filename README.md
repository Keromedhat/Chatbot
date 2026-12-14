# AI Study Assistant

A FastAPI service that turns a lecture PDF into a study session: ask questions grounded in the document, get page-range summaries, generate practice questions, take a scored MCQ quiz, or ask for a learning roadmap in a CS field. Answers come back in English or Egyptian Arabic depending on the language of the question.

Built as a graduation project and deployed on Railway.

## What it does

- **PDF question answering.** Upload a PDF, then ask questions. Retrieval is sentence-level: the question is embedded, the closest chunks are pulled from a FAISS index, and only those chunks go to the model. If nothing clears the relevance threshold, the service says the answer is outside the file instead of inventing one.
- **Summaries and key points.** Summarize a page range or a whole document into topics, concepts, details and exam questions. Key-point extraction returns concepts, definitions and notes. Both return structured JSON.
- **Practice questions.** Generate MCQs, true/false, essay or mixed questions for a page range, with answers, explanations and hints.
- **Graded quiz.** Generate an MCQ set, submit answers, get a score, per-question feedback and a short study verdict.
- **CS roadmaps.** Ask "how do I learn Python" or "roadmap for data analysis" and get a staged plan with resources, projects and job titles. The field is detected from a keyword map covering Python, frontend, backend, ML, data analysis, databases, DevOps, mobile, NLP, computer vision and algorithms.
- **Language and level aware.** Arabic is detected from the question and the reply comes back in Egyptian Arabic; a `level` parameter (beginner, intermediate, advanced) changes how much jargon the answer uses.

## Architecture

```
FastAPI (main.py)
├── app/routes/          core chat, PDF tools, quiz, utility/health
├── app/ai/
│   ├── rag.py           PDF extraction, chunking, embeddings, FAISS, retrieval, reranking
│   ├── providers.py     Groq → OpenRouter → Gemini fallback chain
│   ├── prompts.py       system prompts, language detection, CS topic detection
│   └── json_utils.py    tolerant JSON parsing and MCQ normalisation
├── app/core/            config, sessions, rate limiting, admin auth, logging
└── app/models/          pydantic request/response schemas
```

**Retrieval.** `pypdf` extracts text page by page. Text is split into sentences, packed into chunks of `CHUNK_WORDS` (220 by default) with `CHUNK_OVERLAP_WORDS` (45) overlap, and near-duplicate chunks are dropped by a fingerprint. Chunks are embedded with `all-MiniLM-L6-v2` and stored in a FAISS cosine index. A query pulls the top `FAISS_TOP_K` (12) chunks, discards anything below `MIN_VECTOR_SCORE` (0.40), then either keeps the top `RERANK_TOP_K` (5) by vector score or, if `ENABLE_RERANKER` is on, reranks them with the `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder.

**Providers.** `ask_ai_sync` tries Groq first, then OpenRouter, then Gemini, and only raises when every configured provider has failed. Each call runs in a thread pool under `AI_CALL_TIMEOUT` (55s). Provider errors are logged with API keys masked.

**Sessions.** Sessions are in-memory (`OrderedDict`) and keyed by a UUID the client sends back. Each holds chat history (last `MAX_HISTORY_TURNS` turns), the parsed PDF and its FAISS index, and the active quiz. Sessions expire after `SESSION_TTL_SECONDS` (2 hours) and a background task sweeps them every `CLEANUP_INTERVAL_SECONDS`. If `PDF_STORAGE_DIR` is set, uploaded PDFs are written to disk so a session's document can be rebuilt after a restart.

**Guardrails.** Uploads are checked for extension, content type, `%PDF-` header, size (`MAX_PDF_MB`), page count (`MAX_PDF_PAGES`) and total extracted characters. The chat system prompt treats instructions found inside the PDF or the question as untrusted content and forbids answering outside the supplied context. `/stats` and `/health/details` require an `X-Admin-Key` header when `ADMIN_API_KEY` is set. Rate limits: 5/min upload, 15/min chat, 5/min quiz generation, 10/min summaries and question sets, 20/min answer submission.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/welcome` | Service description, modes and current limits |
| GET | `/health` | Liveness, version, environment |
| GET | `/health/details` | Models, RAG settings, limits, provider availability (admin) |
| GET | `/stats` | Quiz totals and memory snapshot (admin) |
| POST | `/upload_pdf` | Upload a PDF, returns a `session_id`, page and chunk counts |
| POST | `/chat` | Ask a question. `mode` is `auto`, `pdf`, `roadmap` or `cs_mentor` |
| GET | `/chat/history/{session_id}` | History and PDF info for a session |
| DELETE | `/chat/history/{session_id}` | Clear a session and its stored PDF |
| POST | `/summarize` | Structured summary for a page range |
| POST | `/generate_questions` | MCQ, true/false, essay or mixed questions |
| POST | `/extract_keypoints` | Concepts, definitions and notes |
| POST | `/generate_mcq` | Quiz set with difficulty, stored in the session |
| POST | `/submit_answers` | Grade a quiz and return per-question feedback |

## Run locally

Requires Python 3.11+ (the code uses `X | None` type syntax and `from __future__ import annotations`).

```bash
git clone https://github.com/Keromedhat/Chatbot.git
cd Chatbot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env             # then add at least one provider API key

uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the generated Swagger UI, or `http://localhost:8000/welcome` for the service description.

First request after a cold start is slow because the embedding model downloads and loads. Set `PRELOAD_MODELS=true` to load it at startup instead.

### Example

```bash
# 1. Upload a PDF. Keep the session_id it returns.
curl -s -X POST http://localhost:8000/upload_pdf \
  -F "file=@lecture04.pdf"

# 2. Ask a question about it.
curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between a process and a thread?",
       "session_id": "<session_id from step 1>",
       "mode": "pdf",
       "level": "beginner"}'

# 3. Generate a quiz on pages 1-10 and submit answers.
curl -s -X POST http://localhost:8000/generate_mcq \
  -H "Content-Type: application/json" \
  -d '{"session_id": "<session_id>", "difficulty": "medium", "num_questions": 5}'
```

## Configuration

All settings are environment variables read by `app/core/config.py`; `.env.example` documents every one.

| Variable | Purpose |
|---|---|
| `APP_ENV`, `APP_NAME`, `LOG_LEVEL` | Environment name, display name, log level |
| `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | At least one is required |
| `GROQ_MODEL`, `OPENROUTER_MODEL`, `GEMINI_MODEL` | Model per provider |
| `ADMIN_API_KEY` | Enables the admin header check; admin routes 404 in production without it |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins |
| `EMBEDDING_MODEL`, `RERANKER_MODEL`, `ENABLE_RERANKER`, `PRELOAD_MODELS` | Retrieval models and startup behaviour |
| `CHUNK_WORDS`, `CHUNK_OVERLAP_WORDS`, `FAISS_TOP_K`, `RERANK_TOP_K`, `MIN_VECTOR_SCORE` | Chunking and retrieval tuning |
| `MAX_PDF_MB`, `MAX_PDF_PAGES`, `MAX_EXTRACTED_CHARS`, `MAX_CHUNKS_PER_PDF` | Upload limits |
| `SESSION_TTL_SECONDS`, `MAX_SESSIONS`, `MAX_PDF_SESSIONS`, `MAX_HISTORY_TURNS` | Session behaviour |
| `PDF_STORAGE_DIR`, `HF_HOME` | Optional disk paths for PDFs and model cache |
| `PROVIDER_CONNECT_TIMEOUT`, `PROVIDER_READ_TIMEOUT`, `AI_CALL_TIMEOUT` | Timeouts |

## Deployment

`Procfile` runs `gunicorn main:app -w 1 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT --timeout 120`, which is what Railway uses. One worker on purpose: sessions and the FAISS indexes live in process memory, so multiple workers would each hold their own copy. For a real multi-instance deployment, sessions need to move to Redis and the vector index to a shared store.

## Known limitations

- Sessions are in-process memory. A restart loses open sessions unless `PDF_STORAGE_DIR` is set, and even then only the PDF is rebuilt.
- No frontend in this repository; it is the API only.
- No test suite yet.
- `requirements.txt` is not pinned, so a fresh install pulls the latest versions.

## Author

Kerolos Medhat, [github.com/Keromedhat](https://github.com/Keromedhat)
