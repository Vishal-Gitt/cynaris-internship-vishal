"""Unit tests for the Week 5 Day 6 token cost audit and semantic cache."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CostAndCacheTests(unittest.TestCase):
    def setUp(self):
        self.cost = _load("cost_audit", "cost audit.py")
        self.cache_mod = _load("semantic_cache", "semantic cache.py")

    def test_cost_calculation_matches_expected_usd_and_inr(self):
        res = self.cost.compute_request_cost(
            input_tokens=8000,
            output_tokens=500,
            input_per_million=5.0,
            output_per_million=15.0,
            inr_per_usd=85.0,
        )
        self.assertAlmostEqual(res["usd"], 0.0475, places=6)
        self.assertAlmostEqual(res["inr"], 4.0375, places=4)

    def test_compression_reduces_tokens_near_target_rate(self):
        long_prompt = " ".join(
            [
                "The retrieval pipeline indexes documents using cosine similarity for semantic search.",
                "Caching repeated prompts prevents redundant inference cost and lowers latency significantly.",
                "Please ensure that in fact this very filler sentence repeats context unnecessarily over and over.",
            ]
            * 40
        )
        out = self.cost.compress_prompt(long_prompt, rate=0.4)
        self.assertLess(out["compressed_tokens"], out["original_tokens"] * 0.55)
        self.assertGreater(out["keyword_retention"], 0.5)

    def test_semantic_cache_hits_above_threshold_and_respects_ttl(self):
        qa_pairs = json.loads((HERE / "qa cache seed.json").read_text(encoding="utf-8"))
        self.assertEqual(len(qa_pairs), 20)
        cache = self.cache_mod.SemanticCache(threshold=0.92, ttl_seconds=60)
        for item in qa_pairs:
            cache.put(item["question"], item["answer"], now=0.0)

        hit = cache.get(qa_pairs[0]["question"], now=10.0)
        self.assertTrue(hit["hit"])
        self.assertGreaterEqual(hit["similarity"], 0.92)

        miss = cache.get("completely unrelated cooking recipe for pasta sauce", now=10.0)
        self.assertFalse(miss["hit"])

        expired = cache.get(qa_pairs[0]["question"], now=120.0)
        self.assertFalse(expired["hit"])

        # Updating an existing key must serve the newest answer, and bounds must be validated
        cache.put("What is quantisation?", "old answer", now=0.0)
        cache.put("What is quantisation?", "new answer", now=10.0)
        self.assertEqual(cache.get("What is quantisation?", now=20.0)["answer"], "new answer")
        with self.assertRaises(ValueError):
            self.cache_mod.SemanticCache(threshold=-0.5, ttl_seconds=60)
        with self.assertRaises(ValueError):
            self.cache_mod.SemanticCache(threshold=0.92, ttl_seconds=-10)

    def test_generate_report_writes_csv_and_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = self.cost.write_audit_outputs(out_dir)
            self.assertTrue((out_dir / "cost report.csv").is_file())
            self.assertTrue((out_dir / "cost chart.png").is_file())
            self.assertGreater(summary["savings_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
