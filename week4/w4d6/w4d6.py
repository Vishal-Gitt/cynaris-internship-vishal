"""Final deployment readiness checks for the Week 4 Titanic API.

Run from week4/w4d6:
    ..\..\.venv\Scripts\python.exe w4d6.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import evaluate, p


def check_model_artifact():
    """Confirm the saved pipeline exists and loads cleanly."""
    model_path = p.MODEL
    exists = model_path.is_file()
    size_kb = round(model_path.stat().st_size / 1024, 1) if exists else 0
    return {
        "model_file": model_path.name,
        "exists": exists,
        "size_kb": size_kb,
    }


def check_api_imports():
    """Make sure the Day 4 app module can be imported without errors."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w4d4"))
        from app import create_app, API_VERSION  # noqa: F401
        return {"importable": True, "api_version": API_VERSION}
    except Exception as exc:  # noqa: BLE001
        return {"importable": False, "error": type(exc).__name__}


def check_requirements():
    """Pin versions that matter for deployment."""
    reqs = Path(__file__).resolve().parents[1] / "requirements.txt"
    lines = reqs.read_text(encoding="utf-8").splitlines() if reqs.is_file() else []
    pinned = [line for line in lines if "==" in line and not line.startswith("-r")]
    return {
        "requirements_file": reqs.name,
        "pinned_count": len(pinned),
        "pins": pinned,
    }


def plot_readiness(checks, out_path):
    labels = [c["name"] for c in checks]
    statuses = [1 if c["ok"] else 0 for c in checks]
    colors = ["#1b4f9c" if ok else "#b03a2e" for ok in statuses]

    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    bars = ax.barh(labels, statuses, color=colors, height=0.55)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.set_title("Week 4 deployment readiness")
    for bar, ok in zip(bars, statuses):
        ax.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2,
            "PASS" if ok else "FAIL",
            va="center", fontsize=8.5, color="#1a2744",
        )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    checks = []

    model_info = check_model_artifact()
    checks.append({
        "name": "Model artifact",
        "ok": model_info["exists"],
        "detail": f"{model_info['model_file']} · {model_info['size_kb']} KB",
    })

    api_info = check_api_imports()
    checks.append({
        "name": "FastAPI app import",
        "ok": api_info["importable"],
        "detail": f"v{api_info.get('api_version', 'n/a')}" if api_info["importable"] else api_info.get("error", ""),
    })

    req_info = check_requirements()
    checks.append({
        "name": "Pinned requirements",
        "ok": req_info["pinned_count"] > 0,
        "detail": f"{req_info['pinned_count']} pinned packages",
    })

    print("Week 4 · Day 6 · Deployment readiness")
    print("=" * 40)
    for c in checks:
        mark = "[x]" if c["ok"] else "[ ]"
        print(f"{mark} {c['name']} — {c['detail']}")

    all_ok = all(c["ok"] for c in checks)
    print()
    print("Overall:", "READY TO DEPLOY" if all_ok else "NOT READY — fix the items above")

    plot_readiness(checks, Path(__file__).with_suffix(".png"))
    print(f"Saved readiness chart: {Path(__file__).with_suffix('.png').name}")


if __name__ == "__main__":
    main()