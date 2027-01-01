# Week 5 — Local Runtime, Vector Search & Cost Audit

Branch: **`feat/aiml-W5-vishal`**

## Runtime Status (Honest Check)
- **Tested and running locally:** Prompt builder & injection guard, deterministic vector store (with optional ChromaDB adapter), semantic search + MMR + evaluation metrics, Q&A bot retrieval + offline fallback, token cost audit + compression + CSV/chart generation, and semantic cache (`25/25` tests passing).
- **Needs local Ollama setup for live generation:** Ollama is not installed on this CPU-only laptop (Intel Iris Xe, ~4.2 GB free RAM). `ollama client.py`, `model compare.py`, and `qa bot.py` handle offline state cleanly and report `offline` rather than fabricating replies.
- **Optional upgrades:** Install `chromadb`, `tiktoken`, `pypdf`, or `sentence-transformers` for persistent ChromaDB storage, exact BPE tokenization, PDF parsing, and neural paraphrase embeddings.

## Structure
| Day | Folder | Deliverables | Verified Tests |
| --- | --- | --- | --- |
| Day 1 | [w5d1](w5d1/) | `ollama client.py`, `model compare.py`, `notes.md` | `6/6` |
| Day 2 | [w5d2](w5d2/) | `prompt lab.py`, `prompts.json`, `notes.md` | `5/5` |
| Day 3 | [w5d3](w5d3/) | `vector store.py`, `sample docs.json`, `notes.md` | `4/4` |
| Day 4 | [w5d4](w5d4/) | `semantic search.py`, `eval queries.json`, `notes.md` | `3/3` |
| Day 5 | [w5d5](w5d5/) | `qa bot.py`, `rag flow.html`, `notes.md` | `3/3` |
| Day 6 | [w5d6](w5d6/) | `cost audit.py`, `semantic cache.py`, `qa cache seed.json`, `cost report.csv`, `cost chart.png`, `routing plan.md` | `4/4` |

## Key Measured Results
- **Semantic search (8 labeled queries, 20 docs):** `recall@3 = 1.0000`, `MRR = 1.0000` (lexical signed-hashing vectors).
- **Prompt compression (`rate=0.4` on ~2,000-token sample):** `2000 → 786` tokens (`0.393` ratio), `1.0` keyword retention (`approx:regex_char_blend`).
- **Daily spend projection (10,000 queries/day, 8,000 in / 500 out baseline, 1 USD = 85 INR):**
  - `Flagship-A ($5/$15)`: `₹40,375.00/day` → `₹12,686.25/day` (`68.58%` savings with cache + compression)
  - `Blended Routed (70% Fast-C / 30% Flagship-A)`: `₹40,375.00/day` → `₹4,105.76/day` (**`89.83%` savings**)

## Run Locally
```powershell
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d1\test w5d1.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d2\test w5d2.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d3\test w5d3.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d4\test w5d4.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d5\test w5d5.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "week5\w5d6\test w5d6.py" -v
```

## Self-Review Checklist
- [x] `25/25` unit tests passing across all 6 days
- [x] No fabricated live Ollama outputs or unmeasured metrics
- [x] Input validation on sampling parameters, chunk overlap, injection patterns, and cache TTL
- [x] Architecture diagram passes automated checks
- [x] Clean branch (`feat/aiml-W5-vishal`) with automated CI workflow
