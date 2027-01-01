"""Side-by-side comparison of local models (llama3.2:3b vs qwen2.5:3b)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Sequence

import httpx

HERE = Path(__file__).resolve().parent


def _load_client():
    spec = importlib.util.spec_from_file_location("w5d1_ollama_client", HERE / "ollama client.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load ollama client.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEFAULT_PROMPTS = (
    "Explain the difference between a model parameter and a prompt parameter.",
    "Why would a clinic choose a local 3B model over a cloud API?",
    "How does 4-bit quantisation change RAM use and output quality?",
)


def compare_models(
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    models: Sequence[str] = ("llama3.2:3b", "qwen2.5:3b"),
    system_prompt: str = "Answer in 2 to 4 crisp, factual sentences.",
    http_client: httpx.Client | None = None,
) -> dict:
    """Query each model on the same prompts; mark offline cleanly without fake text."""
    client_mod = _load_client()
    results = []
    live = False
    offline_error: str | None = None
    for prompt in prompts:
        for model in models:
            if offline_error is not None:
                results.append({
                    "prompt": prompt,
                    "model": model,
                    "status": "offline",
                    "response": None,
                    "latency_ms": None,
                    "chars": 0,
                    "note": offline_error,
                })
                continue
            try:
                reply = client_mod.chat(
                    prompt=prompt,
                    model=model,
                    system_prompt=system_prompt,
                    temperature=0.2,
                    http_client=http_client,
                )
                live = True
                results.append({
                    "prompt": prompt,
                    "model": model,
                    "status": "ok",
                    "response": reply["response"],
                    "latency_ms": reply["latency_ms"],
                    "chars": reply["chars"],
                })
            except client_mod.OllamaOfflineError as exc:
                offline_error = str(exc)
                results.append({
                    "prompt": prompt,
                    "model": model,
                    "status": "offline",
                    "response": None,
                    "latency_ms": None,
                    "chars": 0,
                    "note": offline_error,
                })
            except (client_mod.OllamaTimeoutError, httpx.HTTPStatusError) as exc:
                status = "timeout" if isinstance(exc, client_mod.OllamaTimeoutError) else "http_error"
                results.append({
                    "prompt": prompt,
                    "model": model,
                    "status": status,
                    "response": None,
                    "latency_ms": None,
                    "chars": 0,
                    "note": str(exc),
                })
    return {
        "models": list(models),
        "prompt_count": len(prompts),
        "live_inference": live,
        "results": results,
    }


def main() -> None:
    report = compare_models()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
