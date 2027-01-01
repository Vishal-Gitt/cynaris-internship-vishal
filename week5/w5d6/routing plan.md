# Week 5 Day 6 — Local vs. Cloud Routing Strategy

## Decision Rules (Aligned with `cost audit.py`)
| Query Class | Share of Traffic | Route | Why |
| --- | ---: | --- | --- |
| Exact / near-duplicate repeat (cosine `>= 0.92`) | 25.0% | Semantic cache (`semantic cache.py`) | Zero inference spend, instant reply, TTL keeps facts fresh |
| Private notes, short lookup, routine Q&A (70% of uncached) | 52.5% | Local 3B model (`llama3.2:3b`) or `Fast-C ($0.15/$0.60 per 1M)` | Keeps sensitive data on-device and avoids flagship per-token charges |
| Multi-step synthesis or ambiguous edge cases (30% of uncached) | 22.5% | `Flagship-A ($5/$15 per 1M)` | Higher accuracy justifies spend only on escalated queries |

## Cost Controls
1. **Context compression:** Drop filler/redundant sentences before sending (`rate=0.4` cuts input tokens ~60%).
2. **Prefix caching:** Cache stable system prompts so repeated prefixes pay reduced input rates.
3. **Hard budgets:** Log input/output tokens per request and alert when daily INR spend crosses the configured cap.
4. **Honest offline fallback:** Return cited source excerpts rather than guessing when the local runtime is offline.
