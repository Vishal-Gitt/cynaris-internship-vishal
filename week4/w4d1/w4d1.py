"""Compare Titanic survival ROC curves and inspect the learning curve."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import evaluate, p


def learning_scores(result):
    """Subsample whole passenger profiles within each training fold."""
    x, y = result["train"], result["target"]
    profiles = p.profiles(x).to_numpy()
    chosen = result["models"][result["choice"]]
    rng = np.random.default_rng(p.SEED)
    rows = []
    for train, valid in p.folds(x, y):
        groups = rng.permutation(np.unique(profiles[train]))
        for fraction in (0.25, 0.5, 0.75, 1.0):
            sample = groups[:round(fraction * len(groups))]
            subset = train[np.isin(profiles[train], sample)]
            fitted = clone(chosen).fit(x.iloc[subset], y.iloc[subset])
            row = {"Profiles (%)": int(100 * fraction)}
            for label, idx in (("Train", subset), ("Validation", valid)):
                scores = fitted.predict_proba(x.iloc[idx])[:, 1]
                row[label] = roc_auc_score(y.iloc[idx], scores)
            rows.append(row)
    return pd.DataFrame(rows).groupby("Profiles (%)").mean()


def plot_curves(result, learning):
    fig, (roc, curve) = plt.subplots(
        1, 2, figsize=(11, 4.8), layout="constrained"
    )
    colors = ["#006e75", "#b84b1c", "#51499b"]
    for (name, scores), color in zip(result["scores"].items(), colors):
        fpr, tpr, _ = roc_curve(result["truth"], scores)
        auc = result["metrics"].loc[name, "AUC"]
        roc.plot(fpr, tpr, label=f"{name}  {auc:.3f}", color=color, lw=2)
    roc.plot([0, 1], [0, 1], "--", color="#909090", lw=1)
    roc.set(
        title="Survival ROC on the Week 3 holdout",
        xlabel="False positive rate", ylabel="True positive rate",
        xlim=(0, 1), ylim=(0, 1.02),
    )
    roc.legend(loc="lower right", frameon=False, title="Model and AUC")
    learning.plot(ax=curve, marker="o", color=colors[:2], lw=2)
    curve.set(
        title=f"{result['choice']} learning curve",
        xlabel="Share of training profiles (%)", ylabel="Mean fold AUC",
        xticks=learning.index,
    )
    for ax in (roc, curve):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    return fig


def main():
    result = evaluate()
    comparison = result["fold_auc"].mean().to_frame("Mean CV AUC")
    comparison["Fold SD"] = result["fold_auc"].std()
    comparison["Holdout AUC"] = result["metrics"]["AUC"]
    print(comparison.round(4).to_string())
    print("Highest mean grouped CV AUC:", result["choice"])
    learning = learning_scores(result)
    print(learning.round(4).to_string())
    fig = plot_curves(result, learning)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
