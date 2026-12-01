"""Retrieval-Augmented Generation modules (Challenges 4 & 5)."""

from .advanced import (
    DEFAULT_ADVANCED_DB,
    AdvancedRAGAnswer,
    AdvancedRAGStore,
    answer_with_advanced_rag,
    chunk_structure_aware,
    rewrite_query,
)
from .eval_rag import format_ablation_markdown, run_rag_ablation
from .naive import DEFAULT_VECTOR_DB, Chunk, NaiveRAGStore, ScoredChunk, answer_with_naive_rag, ingest_policies

__all__ = [
    "DEFAULT_ADVANCED_DB",
    "DEFAULT_VECTOR_DB",
    "AdvancedRAGAnswer",
    "AdvancedRAGStore",
    "Chunk",
    "NaiveRAGStore",
    "ScoredChunk",
    "answer_with_advanced_rag",
    "answer_with_naive_rag",
    "chunk_structure_aware",
    "format_ablation_markdown",
    "ingest_policies",
    "rewrite_query",
    "run_rag_ablation",
]
