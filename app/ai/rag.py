from __future__ import annotations

import json
import logging
import re
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.config import settings
from app.models.schemas import PdfRecord

logger = logging.getLogger("ai_study_assistant.rag")

PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}

_embedder: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None
_reranker_unavailable = False
model_load_lock = threading.Lock()
reranker_lock = threading.Lock()


def safe_filename(filename: Optional[str]) -> str:
    cleaned = (filename or "uploaded.pdf").replace("\\", "/").split("/")[-1].strip()
    return cleaned[:180] or "uploaded.pdf"


async def read_upload_limited(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > settings.MAX_PDF_BYTES:
                raise HTTPException(status_code=413, detail=f"PDF size exceeds {settings.MAX_PDF_MB}MB limit.")
            chunks.append(chunk)
    finally:
        await file.close()
    return b"".join(chunks)


def validate_pdf_upload(file: UploadFile, raw_bytes: bytes) -> str:
    filename = safe_filename(file.filename)
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")
    if file.content_type and file.content_type not in PDF_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Upload content type must be PDF.")
    if len(raw_bytes) < 5 or not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file header.")
    return filename


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def read_pdf_full(file_bytes: bytes) -> tuple[str, list[str]]:
    try:
        reader = PdfReader(BytesIO(file_bytes), strict=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read PDF file.") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Encrypted PDFs are not supported.") from exc

    if len(reader.pages) > settings.MAX_PDF_PAGES:
        raise HTTPException(status_code=413, detail=f"PDF has too many pages. Limit is {settings.MAX_PDF_PAGES}.")

    pages: list[str] = []
    extracted_chars = 0
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = normalize_text(text)
        extracted_chars += len(text)
        if extracted_chars > settings.MAX_EXTRACTED_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Extracted PDF text is too large. Limit is {settings.MAX_EXTRACTED_CHARS:,} characters.",
            )
        pages.append(text)

    full_text = "\n\n".join(page for page in pages if page)
    return full_text, pages


def split_sentences(text: str) -> list[str]:
    text = clean_inline(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?؟。؛])\s+|\n+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_long_sentence(sentence: str, page_number: int) -> list[str]:
    words = sentence.split()
    result: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + settings.CHUNK_WORDS)
        result.append(f"[Page {page_number}] {' '.join(words[start:end]).strip()}")
        if end >= len(words):
            break
        start = max(start + 1, end - settings.CHUNK_OVERLAP_WORDS)
    return result


def fingerprint(text: str) -> str:
    text = re.sub(r"\bpage\s+\d+\b", "page", text.lower())
    text = re.sub(r"\d+", "0", text)
    return re.sub(r"\W+", "", text)[:500]


def make_chunks_from_pages(pages: list[str]) -> list[str]:
    chunks: list[str] = []
    seen: set[str] = set()

    for page_number, page_text in enumerate(pages, start=1):
        current: list[str] = []
        current_words = 0

        for sentence in split_sentences(page_text):
            sentence_words = len(sentence.split())
            if sentence_words > settings.CHUNK_WORDS:
                for chunk in chunk_long_sentence(sentence, page_number):
                    key = fingerprint(chunk)
                    if key and key not in seen:
                        seen.add(key)
                        chunks.append(chunk)
                continue

            should_flush = current and current_words + sentence_words > settings.CHUNK_WORDS
            if should_flush:
                chunk_text = f"[Page {page_number}] {' '.join(current).strip()}"
                key = fingerprint(chunk_text)
                if key and key not in seen:
                    seen.add(key)
                    chunks.append(chunk_text)
                overlap_words = " ".join(current).split()[-settings.CHUNK_OVERLAP_WORDS :]
                current = [" ".join(overlap_words)] if overlap_words else []
                current_words = len(overlap_words)

            current.append(sentence)
            current_words += sentence_words

        if current:
            chunk_text = f"[Page {page_number}] {' '.join(current).strip()}"
            key = fingerprint(chunk_text)
            if key and key not in seen:
                seen.add(key)
                chunks.append(chunk_text)

    if len(chunks) > settings.MAX_CHUNKS_PER_PDF:
        raise HTTPException(
            status_code=413,
            detail=f"PDF produced too many chunks. Limit is {settings.MAX_CHUNKS_PER_PDF}.",
        )
    return chunks


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        with model_load_lock:
            if _embedder is None:
                logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
                _embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
                logger.info("Embedding model ready")
    return _embedder


def get_reranker() -> CrossEncoder | None:
    global _reranker, _reranker_unavailable
    if not settings.ENABLE_RERANKER or _reranker_unavailable:
        return None
    if _reranker is None:
        with model_load_lock:
            if _reranker is None and not _reranker_unavailable:
                try:
                    logger.info("Loading reranker model: %s", settings.RERANKER_MODEL)
                    _reranker = CrossEncoder(settings.RERANKER_MODEL)
                    logger.info("Reranker ready")
                except Exception:
                    _reranker_unavailable = True
                    logger.exception("Reranker unavailable; continuing with vector search only")
                    return None
    return _reranker


def encode_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    try:
        vectors = model.encode(
            texts,
            show_progress_bar=False,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype="float32")
    except TypeError:
        vectors = model.encode(texts, show_progress_bar=False, batch_size=32, convert_to_numpy=True)
        return normalize_vectors(vectors)


def build_index(text_chunks: list[str]) -> faiss.Index:
    if not text_chunks:
        raise HTTPException(status_code=400, detail="No searchable text found in PDF.")
    vectors = encode_texts(text_chunks)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_pdf_record(raw_bytes: bytes, filename: str, pdf_path: str | None = None) -> PdfRecord:
    raw_text, pages = read_pdf_full(raw_bytes)
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text. Scanned PDFs need OCR first.")

    chunks = make_chunks_from_pages(pages)
    index = build_index(chunks)
    return {
        "chunks": chunks,
        "pages": pages,
        "faiss_index": index,
        "filename": filename,
        "bytes": len(raw_bytes),
        "uploaded_at": time.time(),
        "embedding_model": settings.EMBEDDING_MODEL,
        "metric": "cosine_similarity",
        "pdf_path": pdf_path,
    }


def find_relevant_chunks(pdf_data: PdfRecord, question: str, top_k: int | None = None) -> list[str]:
    index: faiss.Index | None = pdf_data.get("faiss_index")
    chunks = pdf_data.get("chunks", [])
    if index is None or not chunks or index.ntotal == 0:
        return []

    candidate_count = min(settings.FAISS_TOP_K, index.ntotal)
    q_vec = encode_texts([question])
    similarities, indices = index.search(q_vec, candidate_count)

    candidates: list[tuple[float, str]] = []
    for score, idx in zip(similarities[0], indices[0]):
        if idx == -1 or idx >= len(chunks):
            continue
        score_float = float(score)
        if score_float >= settings.MIN_VECTOR_SCORE:
            candidates.append((score_float, chunks[idx]))

    if not candidates:
        return []

    max_chunks = top_k or settings.RERANK_TOP_K
    reranker = get_reranker()
    if reranker is None:
        return [chunk for _, chunk in sorted(candidates, key=lambda item: item[0], reverse=True)[:max_chunks]]

    try:
        pairs = [[question, chunk] for _, chunk in candidates]
        with reranker_lock:
            rerank_scores = reranker.predict(pairs)
        ranked = sorted(zip(rerank_scores, candidates), key=lambda item: float(item[0]), reverse=True)
        return [chunk for _, (_, chunk) in ranked[:max_chunks]]
    except Exception:
        logger.exception("Reranker failed; falling back to vector ranking")
        return [chunk for _, chunk in sorted(candidates, key=lambda item: item[0], reverse=True)[:max_chunks]]


PAGE_RANGE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")


def parse_page_range(page_range: Optional[str], total_pages: int) -> tuple[int, int]:
    if not page_range:
        return 0, total_pages - 1
    match = PAGE_RANGE_RE.fullmatch(page_range.strip())
    if not match:
        raise HTTPException(status_code=400, detail="page_range must be like '1-5' or '3'.")
    start = int(match.group(1)) - 1
    end = int(match.group(2)) - 1 if match.group(2) else start
    if start < 0 or end >= total_pages or start > end:
        raise HTTPException(status_code=400, detail=f"page_range '{page_range}' out of bounds. PDF has {total_pages} pages.")
    return start, end


def get_pages_text(pdf_data: PdfRecord, page_range: Optional[str]) -> str:
    pages = pdf_data.get("pages", [])
    if not pages:
        return ""
    start, end = parse_page_range(page_range, len(pages))
    return "\n\n".join(pages[start:end + 1])


def trim_content(text: str, max_chars: int | None = None) -> str:
    limit = max_chars or settings.MAX_CONTENT_CHARS
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n\n[... middle content trimmed ...]\n\n" + text[-half:]


def pdf_storage_path(session_id: str) -> Path | None:
    if not settings.PDF_STORAGE_DIR:
        return None
    return Path(settings.PDF_STORAGE_DIR) / f"{session_id}.pdf"


def pdf_meta_path(session_id: str) -> Path | None:
    if not settings.PDF_STORAGE_DIR:
        return None
    return Path(settings.PDF_STORAGE_DIR) / f"{session_id}.json"


def persist_pdf_bytes(session_id: str, raw_bytes: bytes, filename: str) -> str | None:
    path = pdf_storage_path(session_id)
    meta = pdf_meta_path(session_id)
    if path is None or meta is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw_bytes)
        meta.write_text(json.dumps({"filename": filename}, ensure_ascii=False), encoding="utf-8")
        return str(path)
    except OSError:
        logger.warning("PDF persistence disabled; storage path is not writable")
        return None


def restore_pdf_record(session_id: str) -> PdfRecord | None:
    path = pdf_storage_path(session_id)
    if path is None or not path.exists():
        return None

    filename = f"{session_id}.pdf"
    meta = pdf_meta_path(session_id)
    if meta and meta.exists():
        try:
            filename = json.loads(meta.read_text(encoding="utf-8")).get("filename", filename)
        except Exception:
            filename = f"{session_id}.pdf"

    try:
        raw_bytes = path.read_bytes()
        if not raw_bytes.startswith(b"%PDF-"):
            return None
        return build_pdf_record(raw_bytes, safe_filename(filename), str(path))
    except OSError:
        return None


def remove_persisted_pdf(session_id: str) -> None:
    for path in (pdf_storage_path(session_id), pdf_meta_path(session_id)):
        if path and path.exists():
            path.unlink(missing_ok=True)
