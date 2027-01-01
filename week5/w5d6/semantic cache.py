"""Semantic cache backed by deterministic cosine similarity vectors and TTL expiry."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
W5D3_PATH = HERE.parent / "w5d3" / "vector store.py"


def _load_embedder():
    spec = importlib.util.spec_from_file_location("w5d3_vs_cache", W5D3_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {W5D3_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.embed_text


class SemanticCache:
    """Stores (query_vector, answer, expires_at) pairs and serves hits above threshold."""

    def __init__(self, threshold: float = 0.92, ttl_seconds: float = 3600.0, max_entries: int = 1000):
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be within (0.0, 1.0]")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.threshold = float(threshold)
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self._embed = _load_embedder()
        self._entries: list[dict[str, Any]] = []
        self.hits = 0
        self.misses = 0

    def put(self, question: str, answer: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        self._entries = [e for e in self._entries if e["expires_at"] > ts and e["question"] != question]
        self._entries.append({
            "question": question,
            "answer": answer,
            "vector": self._embed(question),
            "expires_at": ts + self.ttl_seconds,
        })
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]

    def get(self, question: str, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        self._entries = [e for e in self._entries if e["expires_at"] > ts]
        if not self._entries:
            self.misses += 1
            return {"hit": False, "similarity": 0.0, "answer": None, "matched_question": None}

        q_vec = self._embed(question)
        best_entry = None
        best_sim = -1.0
        for entry in self._entries:
            sim = float(np.dot(q_vec, entry["vector"]))
            if sim >= best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            self.hits += 1
            return {
                "hit": True,
                "similarity": round(best_sim, 4),
                "answer": best_entry["answer"],
                "matched_question": best_entry["question"],
            }

        self.misses += 1
        return {
            "hit": False,
            "similarity": round(max(best_sim, 0.0), 4),
            "answer": None,
            "matched_question": None,
        }


def main() -> None:
    seed = json.loads((HERE / "qa cache seed.json").read_text(encoding="utf-8"))
    cache = SemanticCache(threshold=0.92, ttl_seconds=3600.0)
    for item in seed:
        cache.put(item["question"], item["answer"], now=0.0)
    probes = [
        seed[0]["question"],
        seed[4]["question"],
        "What is the boiling point of water at sea level?",
    ]
    out = [{"probe": q, **cache.get(q, now=10.0)} for q in probes]
    print(json.dumps({"entries": len(seed), "hits": cache.hits, "misses": cache.misses, "probes": out}, indent=2))


if __name__ == "__main__":
    main()
