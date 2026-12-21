"""Shared split, scoring, and plotting for the digits exercises."""
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from langgraph.graph import END, START, StateGraph
from sklearn.base import BaseEstimator
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
SEED = 42


def digits_split():
    x, y = load_digits(return_X_y=True, as_frame=True)
    return train_test_split(x, y, test_size=0.25, random_state=SEED, stratify=y)


class ModelState(TypedDict, total=False):
    models: dict[str, BaseEstimator]
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scores: pd.DataFrame


def load_split(_state):
    x_train, x_test, y_train, y_test = digits_split()
    return dict(x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test)


def fit_models(state):
    for model in state["models"].values():
        model.fit(state["x_train"], state["y_train"])
    return {"models": state["models"]}


def score_models(state):
    rows = {}
    for name, model in state["models"].items():
        prediction = model.predict(state["x_test"])
        rows[name] = (
            accuracy_score(state["y_train"], model.predict(state["x_train"])),
            accuracy_score(state["y_test"], prediction),
            f1_score(state["y_test"], prediction, average="macro"),
        )
    scores = pd.DataFrame.from_dict(rows, orient="index", columns=[
        "Training accuracy", "Holdout accuracy", "Holdout macro F1",
    ])
    print(scores.round(3).to_string())
    return {"scores": scores}


def compare(models):
    graph = StateGraph(ModelState)
    graph.add_node("split", load_split)
    graph.add_node("fit", fit_models)
    graph.add_node("score", score_models)
    graph.add_edge(START, "split")
    graph.add_edge("split", "fit")
    graph.add_edge("fit", "score")
    graph.add_edge("score", END)
    return graph.compile().invoke({"models": models})


def save_chart(fig, name):
    try:
        fig.savefig(HERE / name, dpi=135)
    finally:
        plt.close(fig)
