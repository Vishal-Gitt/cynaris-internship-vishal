"""Compare a decision tree and a random forest on handwritten digits."""
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

# Make the shared Week 3 helpers available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import SEED, compare, plt, save_chart


def main():
    # Select tree depth using training folds before scoring the holdout.
    tree = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [2, 4, 6, 8, 12, None]},
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED),
        scoring="f1_macro", return_train_score=True, error_score="raise",
    )
    result = compare({
        "Decision tree": tree,
        "Random forest": RandomForestClassifier(n_estimators=150, random_state=SEED),
    })
    scores = result["scores"]
    print("Selected tree depth:", tree.best_estimator_.get_depth())
    print(f"Best tree CV macro F1: {tree.best_score_:.3f}")
    print("Forest trees:", result["models"]["Random forest"].n_estimators)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    scores[["Training accuracy", "Holdout accuracy"]].plot.bar(
        ax=axes[0], rot=0, color=["#176b78", "#a34e24"], ylim=(0, 1.05),
    )
    axes[0].set(ylabel="Accuracy", title="Tree and forest accuracy")
    depths = [str(p["max_depth"]) for p in tree.cv_results_["params"]]
    axes[1].plot(depths, tree.cv_results_["mean_train_score"], "o-", label="Training fold")
    axes[1].plot(depths, tree.cv_results_["mean_test_score"], "o-", label="Validation fold")
    axes[1].set(title="Tree depth sweep", xlabel="Maximum depth", ylabel="Macro F1")
    axes[1].legend(frameon=False)
    # Impurity importance describes the forest's splits, not causation.
    weights = result["models"]["Random forest"].feature_importances_.reshape(8, 8)
    fig.colorbar(axes[2].imshow(weights, cmap="Blues"), ax=axes[2], label="Importance")
    axes[2].set(title="Forest pixel importance", xlabel="Pixel column", ylabel="Pixel row")
    save_chart(fig, __file__)
    return result


if __name__ == "__main__":
    main()
