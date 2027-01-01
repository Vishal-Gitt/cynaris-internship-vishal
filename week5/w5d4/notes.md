# Week 5 Day 4 — Semantic Search Notes

- Evaluated 8 labeled queries in [`eval queries.json`](eval%20queries.json) against the 20-document corpus using `semantic search.py` (`top_k = 3`, deterministic `2048`-dim signed-hashing vectors).
- **Measured results:** `recall@3 = 1.0000`, `MRR = 1.0000` (all 8 queries returned an expected document at rank 1).
- Supports metadata filtering (`where={"topic": ...}`), minimum cosine score cutoff (`min_score`), and MMR diversity reranking (`use_mmr=True`, `lambda_mult`).
- **Honest limit:** Hashing vectors rely on lexical unigram/bigram overlap rather than dense neural semantics; swap in `sentence-transformers` embeddings or Ollama embeddings when evaluating paraphrased queries with zero shared words.
