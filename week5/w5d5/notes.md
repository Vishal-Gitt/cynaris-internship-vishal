# Week 5 Day 5 — Local Q&A Bot Notes

- [`qa bot.py`](qa%20bot.py) connects safety screening (`w5d2`), vector retrieval (`w5d3`/`w5d4`), and Ollama chat (`w5d1`) into a single CLI (`--ask`, `--topic`, `--top-k`, `--status`).
- Prompt-override phrases are blocked before retrieval and generation (`generation_status: "blocked_injection"`).
- When Ollama is offline on `127.0.0.1:11434`, the bot returns top-3 cited excerpts and `generation_status: "ollama_offline"` without inventing prose.
- Architecture diagram: [`rag flow.html`](rag%20flow.html) (uses the default cool editorial light palette and system font stacks so it renders completely offline).
