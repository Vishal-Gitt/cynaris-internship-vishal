"""Unit tests for the Week 5 Day 4 semantic search and evaluation helpers."""

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SemanticSearchTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load("semantic_search", "semantic search.py")
        self.queries = json.loads((HERE / "eval queries.json").read_text(encoding="utf-8"))

    def test_search_applies_min_score_and_metadata_filter(self):
        hits = self.mod.semantic_search(
            query="vector database cosine similarity",
            top_k=3,
            where={"topic": "retrieval"},
            min_score=0.05,
        )
        self.assertGreaterEqual(len(hits), 1)
        for row in hits:
            self.assertEqual(row["metadata"]["topic"], "retrieval")
            self.assertGreaterEqual(row["score"], 0.05)

    def test_mmr_rerank_returns_requested_count_without_duplicates(self):
        hits = self.mod.semantic_search(query="model evaluation calibration", top_k=6, use_mmr=True, lambda_mult=0.6)
        self.assertEqual(len(hits), 6)
        ids = [h["id"] for h in hits]
        self.assertEqual(len(ids), len(set(ids)))

    def test_eval_suite_meets_reasonable_recall_and_mrr(self):
        self.assertGreaterEqual(len(self.queries), 8)
        report = self.mod.evaluate_queries(self.queries, top_k=3)
        self.assertGreaterEqual(report["recall_at_k"], 0.75)
        self.assertGreaterEqual(report["mrr"], 0.60)
        self.assertEqual(len(report["rows"]), len(self.queries))


if __name__ == "__main__":
    unittest.main()
