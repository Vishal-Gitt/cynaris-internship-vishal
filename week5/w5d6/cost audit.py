"""Token economics audit, extractive prompt compression and INR cost chart."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INR_PER_USD = 85.0
DAILY_QUERIES = 10_000
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "will", "please",
    "very", "fact", "over", "into", "also", "then", "than", "such", "ensure",
}

# Neutral tier labels matching the lesson's per-1M token pricing benchmarks
PRICE_TIERS = (
    ("Flagship-A ($5/$15)", 5.00, 15.00),
    ("Balanced-B ($3/$15)", 3.00, 15.00),
    ("Fast-C ($0.15/$0.60)", 0.15, 0.60),
    ("Economy-D ($0.10/$0.40)", 0.10, 0.40),
)


PREFIX_CACHE_SHARE = 0.25
PREFIX_CACHE_DISCOUNT = 0.90
PREFIX_BILLING_MULTIPLIER = 1.0 - (PREFIX_CACHE_SHARE * PREFIX_CACHE_DISCOUNT)


@lru_cache(maxsize=1)
def _get_tiktoken_encoder():
    if importlib.util.find_spec("tiktoken") is None:
        return None
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except (ImportError, OSError, ValueError):
        return None


def count_tokens(text: str) -> tuple[int, str]:
    """Use cached tiktoken encoder when available; fall back to regex approximation."""
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text)), "tiktoken:cl100k_base"
    approx = max(len(TOKEN_RE.findall(text)), math.ceil(len(text) / 4)) if text else 0
    return approx, "approx:regex_char_blend"


def compute_request_cost(
    input_tokens: int,
    output_tokens: int,
    input_per_million: float,
    output_per_million: float,
    inr_per_usd: float = INR_PER_USD,
) -> dict[str, float]:
    usd = (input_tokens / 1_000_000.0) * input_per_million + (output_tokens / 1_000_000.0) * output_per_million
    return {"usd": usd, "inr": usd * inr_per_usd}


def compress_prompt(text: str, rate: float = 0.4) -> dict:
    """Deterministic extractive sentence compressor keeping top-scoring sentences."""
    if not (0.1 <= rate <= 1.0):
        raise ValueError("rate must be between 0.1 and 1.0")
    orig_tokens, method = count_tokens(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= 1:
        return {
            "method": method,
            "original_tokens": orig_tokens,
            "compressed_tokens": orig_tokens,
            "ratio": 1.0,
            "keyword_retention": 1.0,
            "compressed_text": text,
        }

    # Score unique sentences higher by informative word density (penalize filler/duplicates)
    freq = Counter(w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 3)
    scored = []
    seen = set()
    for idx, sent in enumerate(sentences):
        norm = sent.lower()
        words = [w for w in WORD_RE.findall(norm) if w not in STOPWORDS and len(w) > 3]
        dup_penalty = 0.05 if norm in seen else 1.0
        seen.add(norm)
        density = (sum(1.0 / max(freq[w], 1) for w in set(words)) * 10.0) if words else 0.0
        scored.append((density * dup_penalty, idx, sent))

    scored.sort(key=lambda row: row[0], reverse=True)
    target_tokens = max(1, int(orig_tokens * rate))
    chosen: list[tuple[int, str]] = []
    used = 0
    for _, idx, sent in scored:
        st_toks, _ = count_tokens(sent)
        if chosen and (used + st_toks > target_tokens):
            continue
        chosen.append((idx, sent))
        used += st_toks
        if used >= target_tokens:
            break

    chosen.sort(key=lambda row: row[0])
    compressed_text = " ".join(s for _, s in chosen)
    comp_tokens, _ = count_tokens(compressed_text)

    orig_kw = set(w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 4)
    comp_kw = set(w for w in WORD_RE.findall(compressed_text.lower()) if w not in STOPWORDS and len(w) > 4)
    retention = round(len(orig_kw & comp_kw) / max(len(orig_kw), 1), 4)
    return {
        "method": method,
        "original_tokens": orig_tokens,
        "compressed_tokens": comp_tokens,
        "ratio": round(comp_tokens / max(orig_tokens, 1), 4),
        "keyword_retention": retention,
        "compressed_text": compressed_text,
    }


def write_audit_outputs(out_dir: Path | None = None) -> dict:
    """Compute baseline vs optimised spend (compression + caching + routing) and save CSV + PNG."""
    target = out_dir or HERE
    target.mkdir(parents=True, exist_ok=True)

    # Assumptions: 8,000 input / 500 output baseline RAG query, 10,000 queries/day
    # Optimised mix: 25% semantic cache hit (0 tokens), 40% compression on remaining,
    # 70% routed to Fast-C/local and 30% to Flagship/Balanced tier.
    base_in, base_out = 8000, 500
    opt_in = int(base_in * 0.40)
    cache_hit_rate = 0.25
    routed_share_fast = 0.70
    paid_fraction = 1.0 - cache_hit_rate

    rows = []
    for name, in_price, out_price in PRICE_TIERS:
        base_req = compute_request_cost(base_in, base_out, in_price, out_price)
        base_daily_inr = base_req["inr"] * DAILY_QUERIES

        # Apply compression + semantic caching + 90% discount on the 25% shared system prefix
        cached_in = opt_in * PREFIX_BILLING_MULTIPLIER
        opt_req = compute_request_cost(cached_in, base_out, in_price, out_price)
        opt_daily_inr = opt_req["inr"] * DAILY_QUERIES * paid_fraction

        rows.append({
            "tier": name,
            "input_usd_per_1m": in_price,
            "output_usd_per_1m": out_price,
            "baseline_daily_inr": round(base_daily_inr, 2),
            "optimised_daily_inr": round(opt_daily_inr, 2),
            "savings_pct": round((1.0 - opt_daily_inr / base_daily_inr) * 100.0, 2),
        })

    # Blended routing line: 70% Fast-C + 30% Flagship-A of uncached traffic (52.5% / 22.5% overall)
    flag_base_daily = rows[0]["baseline_daily_inr"]
    blended_opt_daily = (
        routed_share_fast * rows[2]["optimised_daily_inr"]
        + (1.0 - routed_share_fast) * rows[0]["optimised_daily_inr"]
    )
    blended_savings = round((1.0 - blended_opt_daily / flag_base_daily) * 100.0, 2)
    rows.append({
        "tier": "Blended Routed (70/30)",
        "input_usd_per_1m": "blended",
        "output_usd_per_1m": "blended",
        "baseline_daily_inr": round(flag_base_daily, 2),
        "optimised_daily_inr": round(blended_opt_daily, 2),
        "savings_pct": blended_savings,
    })

    csv_path = target / "cost report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    labels = [r["tier"].split(" (")[0] for r in rows]
    base_vals = [r["baseline_daily_inr"] for r in rows]
    opt_vals = [r["optimised_daily_inr"] for r in rows]
    x = range(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar([i - width / 2 for i in x], base_vals, width, label="Baseline (INR/day)", color="#4f5d75")
    ax.bar([i + width / 2 for i in x], opt_vals, width, label="Optimised (INR/day)", color="#bf4520")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Estimated daily spend (INR)")
    ax.set_title("Daily cost audit at 10,000 queries/day (1 USD = 85 INR)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "cost chart.png", dpi=140)
    plt.close(fig)

    return {
        "rows": rows,
        "savings_pct": blended_savings,
        "csv_path": str(csv_path),
        "chart_path": str(target / "cost chart.png"),
        "inr_per_usd": INR_PER_USD,
        "daily_queries": DAILY_QUERIES,
    }


def main() -> None:
    sample_rag = " ".join(
        [
            "The retrieval pipeline indexes documents using cosine similarity for semantic search.",
            "Caching repeated prompts prevents redundant inference cost and lowers latency.",
            "System prompts enforce structured JSON keys and factual grounding rules.",
            "Please remember in fact that filler lines repeat unnecessary words over and over.",
        ]
        * 25
    )
    comp = compress_prompt(sample_rag, rate=0.4)
    summary = write_audit_outputs(HERE)
    print(json.dumps({"compression": {k: v for k, v in comp.items() if k != "compressed_text"}, "audit": summary}, indent=2))


if __name__ == "__main__":
    main()
