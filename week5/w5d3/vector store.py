"""Deterministic local vector store with optional ChromaDB backend and chunking."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
TOKEN_RE = re.compile(r"[a-z0-9]+")
DEFAULT_DIM = 2048


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[str]:
    """Split whitespace-delimited text into overlapping word windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract text from a local PDF when pypdf is installed."""
    if not importlib.util.find_spec("pypdf"):
        raise RuntimeError("Install pypdf (`pip install pypdf`) to extract text from PDF files.")
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def embed_text(text: str, dim: int = DEFAULT_DIM) -> np.ndarray:
    """Deterministic L2-normalized signed hashing embedding over unigrams and bigrams."""
    tokens = TOKEN_RE.findall(text.lower())
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec
    features = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    return all(metadata.get(k) == v for k, v in where.items())


class LocalCosineStore:
    """In-memory cosine-similarity store mirroring ChromaDB's upsert/filter interface."""

    backend_name = "local-cosine"

    def __init__(self, collection_name: str = "knowledge", dim: int = DEFAULT_DIM):
        self.collection_name = collection_name
        self.dim = dim
        self._records: dict[str, dict[str, Any]] = {}

    def add_documents(self, docs: Sequence[dict[str, Any]]) -> None:
        for doc in docs:
            doc_id = str(doc["id"])
            text = str(doc["text"])
            metadata = dict(doc.get("metadata", {}))
            self._records[doc_id] = {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
                "vector": embed_text(text, dim=self.dim),
            }

    def count(self) -> int:
        return len(self._records)

    def delete_collection(self) -> None:
        self._records.clear()

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._records or top_k <= 0:
            return []
        q_vec = embed_text(query_text, dim=self.dim)
        scored = []
        for rec in self._records.values():
            if not _matches_where(rec["metadata"], where):
                continue
            sim = float(np.dot(q_vec, rec["vector"]))
            scored.append({
                "id": rec["id"],
                "text": rec["text"],
                "metadata": dict(rec["metadata"]),
                "score": round(sim, 4),
            })
        scored.sort(key=lambda row: row["score"], reverse=True)
        return scored[:top_k]


class ChromaStoreAdapter:
    """Optional ChromaDB wrapper using the same deterministic embeddings for offline parity."""

    backend_name = "chromadb"

    def __init__(self, collection_name: str = "knowledge", persist_dir: str | Path | None = None, dim: int = DEFAULT_DIM):
        import chromadb

        self.dim = dim
        self._collection_name = collection_name
        self._client = (
            chromadb.PersistentClient(path=str(persist_dir))
            if persist_dir is not None
            else chromadb.EphemeralClient()
        )
        self._collection = self._get_or_create()

    def _get_or_create(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: Sequence[dict[str, Any]]) -> None:
        if not docs:
            return
        ids = [str(d["id"]) for d in docs]
        texts = [str(d["text"]) for d in docs]
        metas = [dict(d.get("metadata", {})) for d in docs]
        vecs = [embed_text(t, dim=self.dim).tolist() for t in texts]
        self._collection.upsert(ids=ids, documents=texts, metadatas=metas, embeddings=vecs)

    def count(self) -> int:
        return int(self._collection.count())

    def delete_collection(self) -> None:
        self._client.delete_collection(self._collection_name)
        self._collection = self._get_or_create()

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.count() == 0 or top_k <= 0:
            return []
        q_vec = embed_text(query_text, dim=self.dim).tolist()
        kwargs: dict[str, Any] = {"query_embeddings": [q_vec], "n_results": min(top_k, self.count())}
        if where:
            if len(where) > 1 and not any(k.startswith("$") for k in where):
                kwargs["where"] = {"$and": [{k: v} for k, v in where.items()]}
            else:
                kwargs["where"] = where
        res = self._collection.query(**kwargs)
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        rows = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            rows.append({
                "id": str(doc_id),
                "text": str(text),
                "metadata": dict(meta or {}),
                "score": round(1.0 - float(dist), 4),
            })
        return rows


def create_store(
    collection_name: str = "knowledge",
    backend: str = "auto",
    persist_dir: str | Path | None = None,
):
    """Return ChromaStoreAdapter when installed and requested, else LocalCosineStore."""
    if backend not in {"auto", "local", "chroma"}:
        raise ValueError(f"Unsupported backend: {backend!r}. Expected 'auto', 'local', or 'chroma'.")
    if backend == "chroma" or (backend == "auto" and importlib.util.find_spec("chromadb") is not None):
        return ChromaStoreAdapter(collection_name=collection_name, persist_dir=persist_dir)
    return LocalCosineStore(collection_name=collection_name)


def load_sample_docs(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or (HERE / "sample docs.json")
    return json.loads(target.read_text(encoding="utf-8"))


def main() -> None:
    docs = load_sample_docs()
    store = create_store(collection_name="week5_demo", backend="auto")
    store.add_documents(docs)
    hits = store.query("cosine similarity semantic search embeddings", top_k=3)
    print(json.dumps({"backend": store.backend_name, "count": store.count(), "top_3": hits}, indent=2))


if __name__ == "__main__":
    main()
