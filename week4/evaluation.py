"""Reproduce the Week 3 Titanic split, then compare its three pipelines."""

import sys
from pathlib import Path

import pandas as pd
from langgraph.graph import END, START, StateGraph
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

# The existing practice folder owns the CSV, feature definitions and split.
PROJECT = Path(__file__).resolve().parents[1] / "practice_project"
sys.path.insert(0, str(PROJECT))
import practice as p

NAMES = {
    "LogisticRegression": "Logistic regression",
    "DecisionTreeClassifier": "Decision tree",
    "RandomForestClassifier": "Random forest",
}


def fit_candidates(state):
    """Select one setting per model with the grouped accuracy grid."""
    x, y = state["train"], state["target"]
    search = p.search_models(x, y)
    grid = p.comparison(search)
    fitted = p.best_by_type(search, grid, x, y)
    models = {label: fitted[key] for key, label in NAMES.items()}
    return {**state, "models": models, "grid": grid, "search": search}


def compare_auc(state):
    """Rank the three fixed settings on the same five training folds."""
    x, y = state["train"], state["target"]
    folds = p.folds(x, y)
    validation = {}
    for name, model in state["models"].items():
        validation[name] = cross_val_score(
            model, x, y, cv=folds, scoring="roc_auc", error_score="raise"
        )
    auc = pd.DataFrame(validation)
    return {**state, "fold_auc": auc, "choice": auc.mean().idxmax()}


def evaluate():
    """Keep test data outside the fit and selection steps."""
    train, test, target, truth = p.split(p.load())
    graph = StateGraph(dict)
    graph.add_node("fit", fit_candidates)
    graph.add_node("compare", compare_auc)
    graph.add_edge(START, "fit")
    graph.add_edge("fit", "compare")
    graph.add_edge("compare", END)
    state = graph.compile().invoke({"train": train[p.RAW], "target": target})

    scores, labels, rows = {}, {}, {}
    for name, model in state["models"].items():
        # Class 1 means survival. ROC uses the full score, not a hard label.
        positive = model.classes_.tolist().index(1)
        scores[name] = model.predict_proba(test[p.RAW])[:, positive]
        labels[name] = model.predict(test[p.RAW])
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, labels[name], average="binary", zero_division=0
        )
        rows[name] = {
            "Accuracy": accuracy_score(truth, labels[name]),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "AUC": roc_auc_score(truth, scores[name]),
        }
    return {
        **state,
        "test": test[p.RAW],
        "truth": truth,
        "scores": scores,
        "labels": labels,
        "metrics": pd.DataFrame.from_dict(rows, orient="index"),
    }
