# Week 5 Day 3 — Vector Store Notes

- [`sample docs.json`](sample%20docs.json) holds 20 structured engineering notes tagged by `topic`, `source`, `year`, and `section`.
- [`vector store.py`](vector%20store.py) provides:
  - `chunk_text()` with configurable word window and overlap.
  - `embed_text()`: deterministic L2-normalized signed-hashing vectors (`512` dims, unigrams + bigrams) using `blake2b` so scores stay reproducible offline and in CI.
  - `ChromaStoreAdapter` (used automatically when `chromadb` is installed) and `LocalCosineStore` (zero-dependency cosine store with identical upsert/filter interface).
  - `extract_pdf_text()` helper when `pypdf` is installed.

## Viva Notes
- **Embedding vs. one-hot encoding:** One-hot vectors are sparse and orthogonal (zero similarity between related words); dense embeddings place semantically close texts near each other.
- **Cosine similarity:** Measures the angle between vectors (`[-1, 1]`), making ranking insensitive to document length.
- **ChromaDB vs. FAISS:** ChromaDB ships persistence and metadata filtering out of the box for small/medium local apps; FAISS excels at raw high-throughput vector indexing where you manage metadata separately.
