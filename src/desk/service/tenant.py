"""Multi-tenant identity, permission propagation, and strict tenant isolation in RAG & memory (Challenge 15)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from desk.rag.embedder import cosine_similarity, embed_local


@dataclass(frozen=True)
class IdentityContext:
    user_id: str
    tenant_id: str
    scopes: frozenset[str]

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


# Default tenant token registry
DEFAULT_TENANT_TOKENS: dict[str, IdentityContext] = {
    "tok-tenant-a-ops": IdentityContext("user-a1", "tenant_a", frozenset({"read", "write"})),
    "tok-tenant-a-read": IdentityContext("user-a2", "tenant_a", frozenset({"read"})),
    "tok-tenant-b-ops": IdentityContext("user-b1", "tenant_b", frozenset({"read", "write"})),
    "tok-admin": IdentityContext("admin-1", "meridian_ops", frozenset({"read", "write", "admin"})),
}


class TenantIsolatedVectorStore:
    """Per-tenant partitioned vector store: Tenant A can never retrieve Tenant B's documents."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_docs (
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    emb_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, doc_id)
                )
                """
            )
            conn.commit()

    def upsert(self, tenant_id: str, doc_id: str, text: str) -> None:
        emb = embed_local(text)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tenant_docs VALUES (?, ?, ?, ?)",
                (tenant_id, doc_id, text, json.dumps(emb)),
            )
            conn.commit()

    def search(self, identity: IdentityContext, query: str, k: int = 4) -> list[dict[str, Any]]:
        q_emb = embed_local(query)
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT doc_id, text, emb_json FROM tenant_docs WHERE tenant_id = ?",
                (identity.tenant_id,),
            ).fetchall()
        scored = [
            {"doc_id": did, "tenant_id": identity.tenant_id, "text": txt, "score": cosine_similarity(q_emb, json.loads(ej))}
            for did, txt, ej in rows
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]


class TenantIsolatedMemoryStore:
    """Per-tenant partitioned long-term memory store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_memory (
                    tenant_id TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, mem_key)
                )
                """
            )
            conn.commit()

    def write(self, identity: IdentityContext, key: str, value: str) -> dict[str, Any]:
        if not identity.has_scope("write"):
            raise PermissionError(f"User '{identity.user_id}' lacks 'write' scope for memory.")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tenant_memory VALUES (?, ?, ?, ?)",
                (identity.tenant_id, key, value, now),
            )
            conn.commit()
        return {"ok": True, "tenant_id": identity.tenant_id, "key": key, "value": value}

    def read(self, identity: IdentityContext, key: str | None = None) -> list[dict[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            if key:
                rows = conn.execute(
                    "SELECT mem_key, mem_value, updated_at FROM tenant_memory WHERE tenant_id = ? AND mem_key = ?",
                    (identity.tenant_id, key),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT mem_key, mem_value, updated_at FROM tenant_memory WHERE tenant_id = ?",
                    (identity.tenant_id,),
                ).fetchall()
        return [{"tenant_id": identity.tenant_id, "key": k, "value": v, "updated_at": ts} for k, v, ts in rows]
