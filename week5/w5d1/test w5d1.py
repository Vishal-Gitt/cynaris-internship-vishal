"""Unit tests for the Week 5 Day 1 local model client and comparison helper."""

import importlib.util
import json
import unittest
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OllamaClientTests(unittest.TestCase):
    def setUp(self):
        self.client_mod = _load("ollama_client", "ollama client.py")
        self.compare_mod = _load("model_compare", "model compare.py")

    def test_list_models_parses_names(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/tags")
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:3b"}]})

        with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434") as http:
            names = self.client_mod.list_models(http_client=http)
        self.assertEqual(names, ["llama3.2:3b", "qwen2.5:3b"])

    def test_chat_sends_system_prompt_and_options(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "Concise answer."}})

        with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434") as http:
            reply = self.client_mod.chat(
                prompt="Explain cosine similarity in one line.",
                model="llama3.2:3b",
                system_prompt="Answer concisely.",
                temperature=0.2,
                http_client=http,
            )
        self.assertEqual(reply["response"], "Concise answer.")
        self.assertEqual(captured["messages"][0]["role"], "system")
        self.assertEqual(captured["messages"][0]["content"], "Answer concisely.")
        self.assertEqual(captured["options"]["temperature"], 0.2)

    def test_offline_connection_raises_clear_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434") as http:
            with self.assertRaises(self.client_mod.OllamaOfflineError):
                self.client_mod.list_models(http_client=http)

    def test_compare_models_reports_offline_without_fabricating_text(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434") as http:
            report = self.compare_mod.compare_models(
                prompts=["What is quantisation?"],
                models=("llama3.2:3b", "qwen2.5:3b"),
                http_client=http,
            )
        self.assertFalse(report["live_inference"])
        self.assertEqual(len(report["results"]), 2)
        for row in report["results"]:
            self.assertEqual(row["status"], "offline")
            self.assertIsNone(row["response"])

    def test_compare_models_records_side_by_side_metrics_when_live(self):
        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            text = f"Reply from {payload['model']}."
            return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})

        with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434") as http:
            report = self.compare_mod.compare_models(
                prompts=["Define overfitting."],
                models=("llama3.2:3b", "qwen2.5:3b"),
                http_client=http,
            )
        self.assertTrue(report["live_inference"])
        self.assertEqual(report["results"][0]["status"], "ok")
        self.assertIn("llama3.2:3b", report["results"][0]["response"])
        self.assertIn("qwen2.5:3b", report["results"][1]["response"])

    def test_timeout_and_http_error_do_not_abort_suite_or_compare(self):
        calls = {"n": 0}

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ReadTimeout("slow cpu", request=request)
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "Recovered."}})

        with httpx.Client(transport=httpx.MockTransport(timeout_handler), base_url="http://127.0.0.1:11434") as http:
            rows = self.client_mod.run_prompt_suite(["p1", "p2"], system_prompt="Be brief.", http_client=http)
        self.assertEqual([r["status"] for r in rows], ["timeout", "ok"])

        def http404_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body["model"] == "missing:3b":
                return httpx.Response(404, json={"error": "model not found"})
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "Found model."}})

        with httpx.Client(transport=httpx.MockTransport(http404_handler), base_url="http://127.0.0.1:11434") as http:
            rep = self.compare_mod.compare_models(["q1"], models=("missing:3b", "llama3.2:3b"), http_client=http)
        self.assertEqual([r["status"] for r in rep["results"]], ["http_error", "ok"])


if __name__ == "__main__":
    unittest.main()
