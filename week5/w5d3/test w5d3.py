"""Unit tests for the Week 5 Day 3 vector store and chunking pipeline."""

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


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load("vector_store", "vector store.py")
        self.docs = json.loads((HERE / "sample docs.json").read_text(encoding="utf-8"))

    def test_sample_docs_has_twenty_items_with_metadata(self):
        self.assertEqual(len(self.docs), 20)
        for doc in self.docs:
            self.assertTrue(doc["id"])
            self.assertTrue(len(doc["text"]) > 40)
            self.assertIn("topic", doc["metadata"])
            self.assertIn("year", doc["metadata"])

    def test_chunk_text_respects_size_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(120))
        chunks = self.mod.chunk_text(text, chunk_size=40, overlap=10)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].split()[-10:], chunks[1].split()[:10])
        with self.assertRaises(ValueError):
            self.mod.chunk_text(text, chunk_size=20, overlap=25)

    def test_local_store_indexes_queries_filters_and_is_idempotent(self):
        store = self.mod.create_store(collection_name="test_docs", backend="local")
        store.add_documents(self.docs)
        self.assertEqual(store.count(), 20)

        # Re-adding the same IDs must upsert instead of duplicating
        store.add_documents(self.docs[:3])
        self.assertEqual(store.count(), 20)

        hits = store.query("cosine similarity semantic search embeddings", top_k=3)
        self.assertEqual(len(hits), 3)
        self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])
        self.assertGreater(hits[0]["score"], 0.1)

        filtered = store.query("model evaluation metrics", top_k=5, where={"topic": "evaluation"})
        self.assertTrue(len(filtered) >= 1)
        for row in filtered:
            self.assertEqual(row["metadata"]["topic"], "evaluation")

    def test_empty_store_query_returns_empty_list(self):
        store = self.mod.create_store(collection_name="empty_docs", backend="local")
        self.assertEqual(store.query("anything", top_k=3), [])
        with self.assertRaises(ValueError):
            self.mod.create_store(backend="invalid_backend")


if __name__ == "__main__":
    unittest.main()
