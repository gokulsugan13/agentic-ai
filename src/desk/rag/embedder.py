"""Dense embedding utilities (live provider API or deterministic local projection)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request

from desk.config import DeskConfig

LOCAL_DIM = 384


def _semantic_tokens(text: str) -> list[str]:
    # Pure dense prose tokenizer: strips alphanumeric catalog codes like MS-VLV-0200
    # and splits on prose words, illustrating why naive dense search misses exact identifiers
    # without hybrid BM25 keyword matching.
    prose_only = re.sub(r"\b[A-Z]{2,}-[A-Z0-9-]+\b", " ", text)
    raw = re.findall(r"[a-z]{3,}", prose_only.lower())
    # Simple suffix stemmer for better semantic recall on prose
    stems: list[str] = []
    for tok in raw:
        for suf in ("ing", "edly", "ies", "ied", "ment", "tion", "s"):
            if len(tok) > len(suf) + 3 and tok.endswith(suf):
                tok = tok[: -len(suf)]
                break
        stems.append(tok)
    return stems


def embed_local(text: str, dim: int = LOCAL_DIM) -> list[float]:
    """Deterministic unit-normalized dense embedding using signed random projections."""
    vec = [0.0] * dim
    tokens = _semantic_tokens(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        # Project each token across 4 hash buckets for smooth distributed representation
        for i in range(0, 16, 4):
            bucket = int.from_bytes(digest[i : i + 2], "big") % dim
            sign = 1.0 if (digest[i + 2] & 1) == 0 else -1.0
            vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def embed_texts(texts: list[str], *, config: DeskConfig | None = None) -> list[list[float]]:
    """Compute dense embeddings via live provider API or deterministic local projection."""
    cfg = config or DeskConfig.from_env()
    if cfg.provider in ("openai", "openai_compat") and cfg.api_key:
        try:
            from openai import OpenAI  # type: ignore

            kwargs: dict = {"api_key": cfg.api_key, "timeout": cfg.timeout_seconds}
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            client = OpenAI(**kwargs)
            resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
            return [list(item.embedding) for item in resp.data]
        except Exception:
            pass
    return [embed_local(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return sum(x * y for x, y in zip(a, b))
