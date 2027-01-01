# Week 5 Day 1 — Local Runtime Notes

- **Goal:** Install Ollama, pull `llama3.2:3b` and `qwen2.5:3b`, test 5 prompts with a system prompt, and compare both models side by side.
- **Current local status:** Ollama is **not installed** on this laptop (Intel Iris Xe CPU-only GPU, ~4.2 GB free RAM). Both [`ollama client.py`](ollama%20client.py) and [`model compare.py`](model%20compare.py) are verified against mocked HTTP transports (`test w5d1.py`, offline and live paths) and cleanly report `status: "offline"` rather than fabricating replies.
- **When running with Ollama installed:**
  1. Start the service (`ollama serve`) on `http://127.0.0.1:11434`.
  2. Pull models: `ollama pull llama3.2:3b` and `ollama pull qwen2.5:3b`.
  3. Run `python "ollama client.py"` and `python "model compare.py"`.

## Viva Notes
- **Model parameter vs. prompt parameter:** Model parameters are learned weights inside the checkpoint file; prompt parameters (`temperature`, `top_p`, `num_predict`) shape token sampling at inference time without changing weights.
- **Why run locally:** Zero per-token bills, works offline, and keeps private/clinical text on the developer machine.
- **Quantisation:** Compressing weights (e.g., FP16 to 4-bit INT4) shrinks RAM use ~3–4× with mild accuracy/perplexity trade-offs on harder reasoning tasks.
