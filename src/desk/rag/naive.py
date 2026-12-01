"""Naive RAG: fixed-size chunking, idempotent vector store, top-k retrieval, and cited QA (Challenge 4)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.config import DeskConfig
from desk.llm import LLMResponse, call_llm_messages
from desk.rag.embedder import cosine_similarity, embed_texts

DEFAULT_VECTOR_DB = Path.cwd() / ".desk" / "naive_vectors.db"

NAIVE_RAG_SYSTEM_PROMPT = (
    "You are Desk, Meridian Supply Co.'s policy assistant.\n"
    "Answer the user's question ONLY using the provided Context chunks.\n"
    "Every claim in your answer MUST include a citation matching the chunk ID, e.g. [02_returns_policy_2026_amendment.md#0].\n"
    "If the provided Context does not contain enough information to answer the question, "
    'reply exactly: "not in the documents".'
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    chunk_index: int
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class NaiveRAGAnswer:
    answer: str
    retrieved: list[ScoredChunk]
    response: LLMResponse


def chunk_fixed(
    text: str,
    source_name: str,
    *,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[Chunk]:
    """Split text into fixed word/token-count chunks with overlap."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: list[Chunk] = []
    idx = 0
    pos = 0
    while pos < len(words):
        piece = " ".join(words[pos : pos + chunk_size])
        chunks.append(
            Chunk(
                chunk_id=f"{source_name}#{idx}",
                source=source_name,
                chunk_index=idx,
                text=piece,
                metadata={"source": source_name, "chunk_index": idx},
            )
        )
        if pos + chunk_size >= len(words):
            break
        pos += step
        idx += 1
    return chunks


class NaiveRAGStore:
    """Idempotent SQLite-backed dense vector store."""

    def __init__(self, db_path: Path = DEFAULT_VECTOR_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        sources = {c.source for c in chunks}
        with self._connect() as conn:
            # Remove stale chunks for re-ingested sources so re-ingest is strictly idempotent
            for src in sources:
                conn.execute("DELETE FROM chunks WHERE source = ?", (src,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (chunk_id, source, chunk_index, text, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.source,
                        c.chunk_index,
                        c.text,
                        json.dumps(c.metadata),
                        json.dumps(emb),
                    )
                    for c, emb in zip(chunks, embeddings)
                ],
            )
            conn.commit()
        return len(chunks)

    def all_chunks(self) -> list[tuple[Chunk, list[float]]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, source, chunk_index, text, metadata_json, embedding_json FROM chunks"
            ).fetchall()
        out: list[tuple[Chunk, list[float]]] = []
        for cid, src, cidx, txt, meta_j, emb_j in rows:
            out.append(
                (
                    Chunk(
                        chunk_id=cid,
                        source=src,
                        chunk_index=cidx,
                        text=txt,
                        metadata=json.loads(meta_j),
                    ),
                    json.loads(emb_j),
                )
            )
        return out

    def search(self, query: str, *, k: int = 4, config: DeskConfig | None = None) -> list[ScoredChunk]:
        q_emb = embed_texts([query], config=config)[0]
        scored: list[ScoredChunk] = []
        for chunk, emb in self.all_chunks():
            score = cosine_similarity(q_emb, emb)
            scored.append(ScoredChunk(chunk=chunk, score=score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


def ingest_policies(
    policies_dir: Path,
    *,
    db_path: Path = DEFAULT_VECTOR_DB,
    chunk_size: int = 120,
    overlap: int = 20,
    config: DeskConfig | None = None,
) -> dict[str, int]:
    """Idempotently ingest all markdown policy files into the Naive RAG store."""
    store = NaiveRAGStore(db_path=db_path)
    md_files = sorted(policies_dir.glob("*.md"))
    all_chunks: list[Chunk] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_fixed(text, path.name, chunk_size=chunk_size, overlap=overlap))

    embeddings = embed_texts([c.text for c in all_chunks], config=config) if all_chunks else []
    store.upsert_chunks(all_chunks, embeddings)
    return {
        "files_ingested": len(md_files),
        "chunks_upserted": len(all_chunks),
        "total_chunks_in_store": store.count(),
    }


def _mock_rag_answer(context_chunks: list[ScoredChunk], question: str) -> str:
    """Grounded extractive responder for mock mode — strictly answers from retrieved chunks."""
    q_words = set(re.findall(r"[a-z0-9-]+", question.lower())) - {
        "what", "is", "the", "for", "meridian", "policy", "how", "many", "days", "are", "can", "we", "a", "an", "in", "of", "to", "and"
    }
    # Require meaningful lexical/SKU overlap with the retrieved chunks, else "not in the documents"
    best_matches: list[tuple[int, ScoredChunk, str]] = []
    for sc in context_chunks:
        chunk_lower = sc.chunk.text.lower()
        # Check exact SKU if question asks for MS-*
        sku_hits = re.findall(r"ms-[a-z0-9-]+", question.lower())
        if sku_hits and not any(sku in chunk_lower for sku in sku_hits):
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\s*\|\s*", sc.chunk.text)
        for sent in sentences:
            s_words = set(re.findall(r"[a-z0-9-]+", sent.lower()))
            overlap_cnt = len(q_words & s_words)
            if overlap_cnt >= 2 or (sku_hits and any(sku in sent.lower() for sku in sku_hits)):
                best_matches.append((overlap_cnt, sc, sent.strip()))

    if not best_matches:
        return "not in the documents"

    best_matches.sort(key=lambda x: x[0], reverse=True)
    top = best_matches[:2]
    parts = [f"{sent} [{sc.chunk.chunk_id}]" for _, sc, sent in top]
    return " ".join(parts)


def answer_with_naive_rag(
    question: str,
    *,
    db_path: Path = DEFAULT_VECTOR_DB,
    k: int = 4,
    config: DeskConfig | None = None,
    transport: Callable | None = None,
) -> NaiveRAGAnswer:
    cfg = config or DeskConfig.from_env()
    store = NaiveRAGStore(db_path=db_path)
    retrieved = store.search(question, k=k, config=cfg)

    if not retrieved:
        resp = LLMResponse(
            text="not in the documents",
            model=cfg.model,
            input_tokens=0,
            output_tokens=4,
            latency_ms=0.0,
            estimated_cost_usd=0.0,
        )
        return NaiveRAGAnswer(answer="not in the documents", retrieved=[], response=resp)

    context_block = "\n\n".join(
        f"[{sc.chunk.chunk_id}] (score={sc.score:.4f})\n{sc.chunk.text}" for sc in retrieved
    )
    messages = [
        {"role": "system", "content": NAIVE_RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {question}",
        },
    ]

    if cfg.provider == "mock" and transport is None:
        answer_text = _mock_rag_answer(retrieved, question)
        in_tok = max(20, sum(len(m["content"].split()) for m in messages) * 2)
        out_tok = max(4, len(answer_text.split()) * 2)
        resp = LLMResponse(
            text=answer_text,
            model=cfg.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=1.0,
            estimated_cost_usd=0.0,
        )
    else:
        resp = call_llm_messages(messages, config=cfg, temperature=0.0, transport=transport)

    return NaiveRAGAnswer(answer=resp.text, retrieved=retrieved, response=resp)
