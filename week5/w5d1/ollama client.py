"""Minimal HTTP client for a local Ollama server (http://127.0.0.1:11434)."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MODEL = "llama3.2:3b"


class OllamaOfflineError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(RuntimeError):
    """Raised when Ollama is reachable but inference exceeded the timeout."""


def _request_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    def _send(client: httpx.Client) -> dict[str, Any]:
        try:
            resp = client.request(method, path, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaOfflineError(
                f"Ollama is not reachable at {base_url}. Install Ollama and run `ollama serve`."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out after {timeout}s on {path}. Retry with a shorter prompt or larger timeout."
            ) from exc

    if http_client is not None:
        return _send(http_client)
    with httpx.Client(base_url=base_url) as client:
        return _send(client)


def list_models(
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 5.0,
    http_client: httpx.Client | None = None,
) -> list[str]:
    """Return installed local model names from GET /api/tags."""
    data = _request_json("GET", "/api/tags", base_url=base_url, timeout=timeout, http_client=http_client)
    return [str(item["name"]) for item in data.get("models", []) if "name" in item]


def chat(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system_prompt: str = "",
    temperature: float = 0.2,
    top_p: float = 0.9,
    num_predict: int = 256,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call POST /api/chat with optional system prompt and sampling controls."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "num_predict": int(num_predict),
        },
    }
    started = time.perf_counter()
    data = _request_json("POST", "/api/chat", payload=body, base_url=base_url, timeout=timeout, http_client=http_client)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    text = str(data.get("message", {}).get("content", "")).strip()
    return {
        "model": model,
        "response": text,
        "latency_ms": elapsed_ms,
        "chars": len(text),
    }


def run_prompt_suite(
    prompts: list[str],
    system_prompt: str,
    model: str = DEFAULT_MODEL,
    http_client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Run a list of prompts through Ollama chat and collect structured outputs."""
    rows = []
    offline_error: str | None = None
    for idx, prompt in enumerate(prompts, start=1):
        if offline_error is not None:
            rows.append({"index": idx, "prompt": prompt, "status": "offline", "model": model, "response": None, "error": offline_error})
            continue
        try:
            res = chat(prompt, model=model, system_prompt=system_prompt, http_client=http_client)
            rows.append({"index": idx, "prompt": prompt, "status": "ok", **res})
        except OllamaOfflineError as exc:
            offline_error = str(exc)
            rows.append({"index": idx, "prompt": prompt, "status": "offline", "model": model, "response": None, "error": offline_error})
        except (OllamaTimeoutError, httpx.HTTPStatusError) as exc:
            status = "timeout" if isinstance(exc, OllamaTimeoutError) else "http_error"
            rows.append({"index": idx, "prompt": prompt, "status": status, "model": model, "response": None, "error": str(exc)})
    return rows


def main() -> None:
    sample_prompts = [
        "Explain quantisation in two sentences.",
        "Difference between model parameters and prompt parameters?",
        "Why use a local model for private medical notes?",
        "What does temperature=0 do during decoding?",
        "Name two trade-offs of running a 3B model on a CPU laptop.",
    ]
    report = run_prompt_suite(
        sample_prompts,
        system_prompt="Be concise, factual, and avoid filler.",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
