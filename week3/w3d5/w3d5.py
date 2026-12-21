"""Compare equal-budget grid and randomized tuning for the scaled RBF SVM."""
import sys
from pathlib import Path

from scipy.stats import loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

# Make the shared Week 3 helpers available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import SEED, compare, plt, save_chart
from w3d4.w3d4 import svm_pipeline


def main():
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    common = dict(cv=cv, scoring="f1_macro", error_score="raise")
    models = {
        "Grid search": GridSearchCV(
            svm_pipeline(), {"svc__C": [1, 3, 10, 30], "svc__gamma": ["scale", .002, .01]}, **common,
        ),
        "Random search": RandomizedSearchCV(
            svm_pipeline(), {"svc__C": loguniform(.5, 50), "svc__gamma": loguniform(.0005, .05)},
            n_iter=12, random_state=SEED, **common,
        ),
    }
    result = compare(models)
    for name, fitted in models.items():
        params = fitted.best_params_
        print(f"{name}: {len(fitted.cv_results_['params'])} candidates, "
              f"CV macro F1 {fitted.best_score_:.3f}, "
              f"C={params['svc__C']:.4g}, gamma={params['svc__gamma']}")
    winner = max(models, key=lambda name: models[name].best_score_)
    print(f"Selected by CV only: {winner}")
    fig, ax = plt.subplots(figsize=(5.8, 3.5), layout="constrained")
    summary = result["scores"][["Holdout macro F1"]].assign(
        **{"CV macro F1": [model.best_score_ for model in models.values()]}
    )
    summary.plot.bar(ax=ax, rot=0, color=["#176b78", "#a34e24"], ylim=(0, 1.07))
    ax.set(title="Twelve candidates per search", ylabel="Macro F1")
    save_chart(fig, __file__)
    return result


if __name__ == "__main__":
    main()
