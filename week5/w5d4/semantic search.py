"""Semantic search with metadata filters, score cutoff, MMR reranking and metrics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
W5D3_PATH = HERE.parent / "w5d3" / "vector store.py"


def _load_store_module():
    spec = importlib.util.spec_from_file_location("w5d3_vector_store", W5D3_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {W5D3_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mmr_rerank(
    query_vec: np.ndarray,
    candidates: list[dict[str, Any]],
    embed_fn,
    top_k: int,
    lambda_mult: float = 0.65,
) -> list[dict[str, Any]]:
    if not candidates or top_k <= 0:
        return []
    cand_vecs = [embed_fn(row["text"]) for row in candidates]
    selected: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected) < top_k:
        best_idx = remaining[0]
        best_score = -1e9
        for idx in remaining:
            rel = float(np.dot(query_vec, cand_vecs[idx]))
            div = max((float(np.dot(cand_vecs[idx], cand_vecs[s])) for s in selected), default=0.0)
            mmr = lambda_mult * rel - (1.0 - lambda_mult) * div
            if mmr > best_score:
                best_score = mmr
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected]


def semantic_search(
    query: str,
    top_k: int = 3,
    where: dict[str, Any] | None = None,
    min_score: float = 0.0,
    use_mmr: bool = False,
    lambda_mult: float = 0.65,
    backend: str = "local",
    _store=None,
    _vs=None,
) -> list[dict[str, Any]]:
    """Run vector search over the 20-document corpus with optional filtering and MMR."""
    vs = _vs or _load_store_module()
    store = _store
    if store is None:
        store = vs.create_store(collection_name="week5_search", backend=backend)
        store.add_documents(vs.load_sample_docs())

    fetch_k = max(top_k * 3, 10) if use_mmr else top_k
    hits = store.query(query, top_k=fetch_k, where=where)
    hits = [h for h in hits if h["score"] >= min_score]
    if use_mmr:
        q_vec = vs.embed_text(query)
        return _mmr_rerank(q_vec, hits, vs.embed_text, top_k=top_k, lambda_mult=lambda_mult)
    return hits[:top_k]


def evaluate_queries(queries: Sequence[dict[str, Any]], top_k: int = 3, backend: str = "local") -> dict[str, Any]:
    """Compute hit rate (recall@k) and MRR across labeled evaluation queries."""
    vs = _load_store_module()
    store = vs.create_store(collection_name="week5_search", backend=backend)
    store.add_documents(vs.load_sample_docs())

    rows = []
    hits = 0
    rr_sum = 0.0

    for item in queries:
        expected = set(item["expected_ids"])
        results = semantic_search(
            query=item["query"],
            top_k=top_k,
            where=item.get("where"),
            backend=backend,
            _store=store,
            _vs=vs,
        )
        returned_ids = [r["id"] for r in results]
        matched_rank = None
        for rank, doc_id in enumerate(returned_ids, start=1):
            if doc_id in expected:
                matched_rank = rank
                break
        if matched_rank is not None:
            hits += 1
            rr_sum += 1.0 / matched_rank
        rows.append({
            "query": item["query"],
            "expected": sorted(expected),
            "returned": returned_ids,
            "top_score": results[0]["score"] if results else 0.0,
            "rank": matched_rank,
        })

    total = max(len(queries), 1)
    return {
        "top_k": top_k,
        "recall_at_k": round(hits / total, 4),
        "mrr": round(rr_sum / total, 4),
        "rows": rows,
    }


def main() -> None:
    queries = json.loads((HERE / "eval queries.json").read_text(encoding="utf-8"))
    report = evaluate_queries(queries, top_k=3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
