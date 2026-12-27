"""Smoke-test the Day 4 FastAPI endpoints and save a summary chart."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "practice_project"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))

import practice as p
from app import create_app

PROFILES = [
    ("1st class woman, C", p.SAMPLES[0]),
    ("3rd class man, S", p.SAMPLES[1]),
    (
        "Missing age and port",
        {"pclass": 2, "age": None, "sibsp": 0, "parch": 0, "fare": 20, "sex": "female", "embarked": None},
    ),
    ("Unseen port (Z)", {**p.SAMPLES[0], "embarked": "Z"}),
]


def measure_endpoints(client: TestClient, repeats: int = 30) -> dict:
    """Exercise every route and record local TestClient timings in milliseconds."""
    health = client.get("/health")
    health.raise_for_status()

    profile_rows = []
    for name, payload in PROFILES:
        resp = client.post("/predict", json=payload)
        resp.raise_for_status()
        body = resp.json()
        profile_rows.append({"profile": name, **body})

    batch_payload = {"passengers": [row for _, row in PROFILES]}
    batch_resp = client.post("/predict/batch", json=batch_payload)
    batch_resp.raise_for_status()
    batch_body = batch_resp.json()

    invalid_resp = client.post("/predict", json={**p.SAMPLES[0], "pclass": 5})
    assert invalid_resp.status_code == 422, f"Expected 422, got {invalid_resp.status_code}"

    timings: dict[str, list[float]] = {"GET /health": [], "POST /predict": [], "POST /predict/batch": []}
    # One warm-up per route keeps first-call overhead out of the summary.
    client.get("/health")
    client.post("/predict", json=p.SAMPLES[0])
    client.post("/predict/batch", json=batch_payload)

    for _ in range(repeats):
        t0 = time.perf_counter()
        client.get("/health")
        timings["GET /health"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        client.post("/predict", json=p.SAMPLES[0])
        timings["POST /predict"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        client.post("/predict/batch", json=batch_payload)
        timings["POST /predict/batch"].append((time.perf_counter() - t0) * 1000.0)

    return {
        "health": health.json(),
        "profiles": profile_rows,
        "batch_count": batch_body["count"],
        "batch_warnings": batch_body["warnings"],
        "invalid_status": invalid_resp.status_code,
        "timings_ms": timings,
    }


def plot_summary(summary: dict, out_path: Path) -> None:
    """Plot predicted survival scores alongside local route latency."""
    profiles = summary["profiles"]
    labels = [row["profile"] for row in profiles]
    probs = [row["survival_probability"] for row in profiles]
    colors = ["#1b4f9c" if row["prediction"] == 1 else "#6c7a8f" for row in profiles]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")

    y_pos = np.arange(len(labels))[::-1]
    bars = axes[0].barh(y_pos, probs, color=colors, height=0.56)
    axes[0].axvline(0.5, color="#b03a2e", linestyle="--", linewidth=1.1)
    axes[0].text(
        0.50,
        3.40,
        "Threshold 0.50",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#b03a2e",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].set_ylim(-0.55, 3.72)
    axes[0].set_xlim(0, 1.16)
    axes[0].set_xlabel("Survival probability")
    axes[0].set_title("Sample predictions from POST /predict")
    for bar, prob in zip(bars, probs):
        axes[0].text(
            prob + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{prob:.3f}",
            va="center",
            fontsize=8.5,
            color="#1a2744",
        )

    routes = list(summary["timings_ms"].keys())
    medians = [float(np.median(summary["timings_ms"][r])) for r in routes]
    p95s = [float(np.percentile(summary["timings_ms"][r], 95)) for r in routes]
    x_pos = np.arange(len(routes))
    w = 0.34
    b1 = axes[1].bar(x_pos - w / 2, medians, width=w, color="#1b4f9c", label="Median")
    b2 = axes[1].bar(x_pos + w / 2, p95s, width=w, color="#8fa8cc", label="95th pct")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(routes, fontsize=8.5)
    axes[1].set_ylabel("Response time (ms)")
    axes[1].set_title("Local TestClient latency (30 runs)")
    axes[1].set_ylim(0, max(p95s) * 1.25)
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")
    for bar in (*b1, *b2):
        val = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(p95s) * 0.02,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1a2744",
        )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> dict:
    with TestClient(create_app()) as client:
        summary = measure_endpoints(client)
    print("GET /health ->", json.dumps(summary["health"]))
    for row in summary["profiles"]:
        warn_tag = f" [warnings: {len(row['warnings'])}]" if row["warnings"] else ""
        print(
            f"POST /predict ({row['profile']}) -> "
            f"{row['label']} ({row['survival_probability']:.4f}){warn_tag}"
        )
    print(
        f"POST /predict/batch -> count={summary['batch_count']}, "
        f"warnings={len(summary['batch_warnings'])}"
    )
    print(f"Invalid payload (pclass=5) -> HTTP {summary['invalid_status']}")
    for route, values in summary["timings_ms"].items():
        print(
            f"Latency {route}: median={np.median(values):.2f} ms, "
            f"p95={np.percentile(values, 95):.2f} ms"
        )
    out_path = HERE / "w4d4.png"
    plot_summary(summary, out_path)
    print(f"Saved chart: {out_path.name}")
    return summary


if __name__ == "__main__":
    main()
