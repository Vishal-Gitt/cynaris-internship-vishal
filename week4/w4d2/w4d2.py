"""Diagnose model complexity and compare two search budgets."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import NAMES, evaluate, p


def sample_grid(result):
    """Try five of the nine Week 3 settings on the same five folds."""
    grid = result["search"]
    return RandomizedSearchCV(
        grid.estimator, grid.param_grid, n_iter=5, cv=grid.cv,
        scoring="accuracy", random_state=p.SEED, error_score="raise",
    ).fit(result["train"], result["target"])


def plot_gaps(grid):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (key, name) in zip(axes, NAMES.items()):
        scores = grid.loc[grid.model == key]
        settings = scores.setting.str.split("=").str[-1].replace(
            {"None": "Unlimited"}
        )
        ax.plot(settings, scores.train, "o-", label="Train", color="#006e75")
        ax.errorbar(
            settings, scores["mean"], yerr=scores["std"], capsize=4,
            fmt="o-", label="Validation ± 1 SD", color="#b84b1c",
        )
        label = "Alpha" if key == "LogisticRegression" else "Maximum depth"
        ax.set(title=name, xlabel=label, ylim=(0.68, 1.0))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean accuracy")
    axes[0].legend(frameon=False, loc="upper left")
    return fig


def main():
    result = evaluate()
    print("Holdout results for survival as the positive class")
    print(result["metrics"].round(4).to_string())
    print("Recommended by mean training-fold ROC-AUC:", result["choice"])
    grid = result["grid"]
    columns = ["model", "setting", "train", "mean", "std"]
    print(grid[columns].round(4).to_string(index=False))
    sampled = sample_grid(result)
    for search in (result["search"], sampled):
        count = len(search.cv_results_["params"])
        print(f"{count} candidates, top CV accuracy {search.best_score_:.4f}")
    fig = plot_gaps(grid)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
