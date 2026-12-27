"""Check if predictions drift when new passenger data arrives.

Run from week4/w4d5:
    ..\..\.venv\Scripts\python.exe w4d5.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import evaluate, p


def simulate_new_data(n_rows=300, seed=7):
    """Pretend a batch of fresh passengers just came in.

    Nothing fancy — just reshuffle the holdout and nudge a couple of
    fields so it's not identical to what we already scored.
    """
    test = evaluate()["test"].copy()
    truth = evaluate()["truth"]
    rng = np.random.default_rng(seed)

    shifted = test.sample(n=n_rows, replace=True, random_state=rng)
    # A small fare nudge — like ticket prices creeping up over time.
    if "fare" in shifted.columns:
        shifted["fare"] = shifted["fare"].fillna(shifted["fare"].median()) * (
            1 + rng.normal(0.05, 0.02, size=len(shifted))
        )
    shifted["fare"] = shifted["fare"].round(2)
    return shifted.reset_index(drop=True)


def score_frame(model, frame):
    """Return survival probabilities for a frame of passenger rows."""
    raw = frame[p.RAW]
    classes = [int(c) for c in model.classes_]
    positive = classes.index(1)
    return model.predict_proba(raw)[:, positive]


def drift_report(baseline_probs, new_probs):
    """Compare two sets of survival scores with a KS test and a histogram."""
    stat, p_value = ks_2samp(baseline_probs, new_probs)
    drift = p_value < 0.05
    return {
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "drift_detected": bool(drift),
        "baseline_mean": float(np.mean(baseline_probs)),
        "new_mean": float(np.mean(new_probs)),
    }


def plot_drift(baseline_probs, new_probs, out_path):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.hist(baseline_probs, bins=20, alpha=0.6, label="Holdout (baseline)",
            color="#1b4f9c", density=True)
    ax.hist(new_probs, bins=20, alpha=0.6, label="New batch (simulated)",
            color="#b84b1c", density=True)
    ax.axvline(np.mean(baseline_probs), color="#1b4f9c", linestyle="--", lw=1)
    ax.axvline(np.mean(new_probs), color="#b84b1c", linestyle="--", lw=1)
    ax.set_xlabel("Predicted survival probability")
    ax.set_ylabel("Density")
    ax.set_title("Prediction distribution drift check")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    result = evaluate()
    model = result["models"][result["choice"]]
    baseline = score_frame(model, result["test"])
    new_batch = simulate_new_data()
    new_probs = score_frame(model, new_batch)
    report = drift_report(baseline, new_probs)

    print(f"Model used: {result['choice']}")
    print(f"Baseline mean survival probability: {report['baseline_mean']:.4f}")
    print(f"New batch mean survival probability: {report['new_mean']:.4f}")
    print(f"KS statistic: {report['ks_statistic']:.4f}")
    print(f"p-value: {report['p_value']:.4f}")
    print("Drift detected:" , report["drift_detected"])

    if report["drift_detected"]:
        print("Note: prediction distribution shifted — worth a closer look before the next release.")
    else:
        print("No significant drift — predictions look stable on the new batch.")

    plot_drift(baseline, new_probs, Path(__file__).with_suffix(".png"))
    print(f"Saved drift chart: {Path(__file__).with_suffix('.png').name}")


if __name__ == "__main__":
    main()