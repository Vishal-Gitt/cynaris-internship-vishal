# Week 5 Day 2 — Prompt Engineering Notes

- [`prompts.json`](prompts.json) defines 5 tested prompt patterns: zero-shot, grounded role prompt, few-shot, strict JSON schema, and 3-step verification checklist.
- [`prompt lab.py`](prompt%20lab.py) validates sampling bounds (`temperature`, `top_p`, `num_predict`), constructs chat message lists with optional few-shot turns, screens inputs for prompt-override phrases, and scores JSON schema compliance plus grounded keyword recall.
- Keep `temperature` at `0.0–0.2` for extraction, classification, and grounded Q&A so answers remain repeatable.
