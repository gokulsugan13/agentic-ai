"""Golden-set RAG evaluation and step-by-step ablation runner (Challenge 5)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from desk.config import DeskConfig
from desk.rag.advanced import AdvancedRAGStore, _mock_advanced_answer, rewrite_query
from desk.rag.naive import NaiveRAGStore, _mock_rag_answer, ingest_policies


def _compute_metrics(
    golden: list[dict[str, Any]],
    retriever_fn,
    answer_fn,
) -> dict[str, float]:
    hits_at_5 = 0
    mrr_sum = 0.0
    faithful_count = 0

    for item in golden:
        expected_sources = set(item["expected_sources"])
        expected_terms = [t.lower() for t in item.get("expected_terms", [])]
        history = item.get("history")
        retrieved = retriever_fn(item["question"], history)

        rank_found: int | None = None
        for idx, sc in enumerate(retrieved[:5], start=1):
            if sc.chunk.source in expected_sources:
                rank_found = idx
                break

        if rank_found is not None:
            hits_at_5 += 1
            mrr_sum += 1.0 / rank_found

        ans = answer_fn(retrieved, item["question"], history).lower()
        # Faithfulness check: answer cites expected source and includes at least one expected term
        cites_expected = any(src.lower() in ans for src in expected_sources)
        has_term = any(term in ans for term in expected_terms) if expected_terms else True
        if cites_expected and has_term and "not in the documents" not in ans:
            faithful_count += 1

    n = max(1, len(golden))
    return {
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "faithfulness": round(faithful_count / n, 4),
    }


def run_rag_ablation(
    golden_set_path: Path,
    policies_dir: Path,
    *,
    config: DeskConfig | None = None,
) -> dict[str, Any]:
    """Run the 5-step RAG ablation study on the 40-question golden set."""
    cfg = config or DeskConfig.from_env()
    golden = json.loads(golden_set_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        naive_db = tmp_dir / "naive.db"
        adv_db = tmp_dir / "adv.db"

        ingest_policies(policies_dir, db_path=naive_db, chunk_size=120, overlap=20, config=cfg)
        naive_store = NaiveRAGStore(naive_db)

        adv_store = AdvancedRAGStore(adv_db)
        adv_store.ingest(policies_dir, config=cfg)

        steps = []

        # Step 1: Naive Baseline (fixed chunking + dense top-5)
        m1 = _compute_metrics(
            golden,
            lambda q, h: naive_store.search(q, k=5, config=cfg),
            lambda ret, q, h: _mock_rag_answer(ret, q),
        )
        steps.append({"step": "1. Naive Baseline (fixed + dense)", **m1})

        # Step 2: + Structure-aware chunking (dense only)
        m2 = _compute_metrics(
            golden,
            lambda q, h: adv_store.search(
                q, history=h, k=5, use_hybrid=False, use_rerank=False, use_rewrite=False, use_metadata_filter=False, config=cfg
            ),
            lambda ret, q, h: _mock_advanced_answer(ret, q),
        )
        steps.append({"step": "2. + Structure-aware chunking", **m2})

        # Step 3: + Hybrid search (BM25 + Dense RRF)
        m3 = _compute_metrics(
            golden,
            lambda q, h: adv_store.search(
                q, history=h, k=5, use_hybrid=True, use_rerank=False, use_rewrite=False, use_metadata_filter=False, config=cfg
            ),
            lambda ret, q, h: _mock_advanced_answer(ret, q),
        )
        steps.append({"step": "3. + Hybrid (BM25 + Dense RRF)", **m3})

        # Step 4: + Reranking (top 20 -> 5)
        m4 = _compute_metrics(
            golden,
            lambda q, h: adv_store.search(
                q, history=h, k=5, use_hybrid=True, use_rerank=True, use_rewrite=False, use_metadata_filter=False, config=cfg
            ),
            lambda ret, q, h: _mock_advanced_answer(ret, q),
        )
        steps.append({"step": "4. + Reranking (20 -> 5)", **m4})

        # Step 5: + Query rewrite + Effective-date metadata filtering
        m5 = _compute_metrics(
            golden,
            lambda q, h: adv_store.search(
                q, history=h, k=5, use_hybrid=True, use_rerank=True, use_rewrite=True, use_metadata_filter=True, config=cfg
            ),
            lambda ret, q, h: _mock_advanced_answer(ret, rewrite_query(q, h, config=cfg)),
        )
        steps.append({"step": "5. + Query rewrite + Effective-date filter", **m5})

    return {
        "golden_questions": len(golden),
        "ablation": steps,
    }


def format_ablation_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"Golden Set Questions: {report['golden_questions']}",
        "",
        "| Step | Recall@5 | MRR | Faithfulness |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for row in report["ablation"]:
        lines.append(
            f"| {row['step']} | {row['recall_at_5']:.4f} | {row['mrr']:.4f} | {row['faithfulness']:.4f} |"
        )
    return "\n".join(lines)
