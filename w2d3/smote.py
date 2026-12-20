"""Measure how SMOTE affects detection of low-rental Bikeshare days."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from langgraph.graph import END, START, StateGraph
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

DAY = Path(__file__).resolve().parent
DATA = DAY.parent / "w2d2" / "rides.csv"
FEATURES = ["temperature", "humidity", "wind"]
LOW_RENTALS = 2000
SEED = 42


@dataclass
class Evaluation:
    metrics: dict[str, float]
    confusion: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    false_positive_rate: np.ndarray
    true_positive_rate: np.ndarray


class State(TypedDict, total=False):
    source: Path
    output: Path
    train: pd.DataFrame
    test: pd.DataFrame
    models: dict[str, Pipeline]
    train_counts: dict[int, int]
    balanced_counts: dict[int, int]
    test_counts: dict[int, int]
    evaluations: dict[str, Evaluation]
    chart: Path


def split_days(state: State) -> dict:
    columns = ["date", "rentals", *FEATURES]
    days = pd.read_csv(state["source"], usecols=columns, parse_dates=["date"])
    if days.isna().any().any() or days["date"].duplicated().any():
        raise ValueError("Expected a complete, unique record for each date.")
    days = days.sort_values("date")
    cut = len(days) * 3 // 4
    return {"train": days.iloc[:cut], "test": days.iloc[cut:]}


def low_rentals(days: pd.DataFrame) -> pd.Series:
    return days["rentals"].lt(LOW_RENTALS).astype(int)


def fit_models(state: State) -> dict:
    train = state["train"]
    x_train = train[FEATURES]
    y_train = low_rentals(train)
    counts = dict(Counter(y_train))
    if not 6 <= counts.get(1, 0) < counts.get(0, 0):
        raise ValueError("SMOTE needs at least six low-rental days as the training minority.")

    models = {}
    for name, sampler in (
        ("Baseline", "passthrough"),
        ("SMOTE", SMOTE(random_state=SEED, k_neighbors=5)),
    ):
        # Scaling comes first so the three measurements have comparable weights
        # in the nearest-neighbor distance. Pipeline resamples during fit only.
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("sample", sampler),
                ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        models[name] = model.fit(x_train, y_train)

    generated = models["SMOTE"].named_steps["sample"].sampling_strategy_[1]
    balanced = {0: counts[0], 1: counts[1] + int(generated)}
    return {"models": models, "train_counts": counts, "balanced_counts": balanced}


def evaluate_models(state: State) -> dict:
    test = state["test"]
    x_test = test[FEATURES]
    y_test = low_rentals(test)
    if y_test.nunique() != 2:
        raise ValueError("The holdout period must contain examples of both classes.")

    evaluations = {}
    for name, model in state["models"].items():
        predictions = model.predict(x_test)
        scores = model.predict_proba(x_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, scores)
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, scores)
        evaluations[name] = Evaluation(
            metrics={
                "Accuracy": accuracy_score(y_test, predictions),
                "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1": f1_score(y_test, predictions, zero_division=0),
                "Average precision": average_precision_score(y_test, scores),
                "ROC AUC": roc_auc_score(y_test, scores),
            },
            confusion=confusion_matrix(y_test, predictions, labels=[0, 1]),
            precision=precision,
            recall=recall,
            false_positive_rate=false_positive_rate,
            true_positive_rate=true_positive_rate,
        )
    return {"evaluations": evaluations, "test_counts": dict(Counter(y_test))}


def save_chart(state: State) -> dict:
    fig = plt.figure(figsize=(13.6, 8.4), layout="constrained")
    rows = fig.add_gridspec(2, 1)
    top = rows[0].subgridspec(1, 3)
    bottom = rows[1].subgridspec(1, 2)
    fig.suptitle("Detecting days with fewer than 2,000 Bikeshare rentals", fontsize=16)

    ax = fig.add_subplot(top[0])
    positions = np.arange(2)
    before, after = state["train_counts"], state["balanced_counts"]
    for offset, label, class_id, color in (
        (-0.18, "2,000 or more", 0, "#1f5a8d"),
        (0.18, "Fewer than 2,000", 1, "#a35024"),
    ):
        bars = ax.bar(positions + offset, [before[class_id], after[class_id]], 0.36,
                      label=label, color=color)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(positions, ["Before SMOTE", "After SMOTE"])
    ax.set_title("Training class counts")
    ax.set_ylabel("Days and synthetic examples")
    ax.set_ylim(0, max(after.values()) * 1.24)
    ax.legend(frameon=False)

    ax = fig.add_subplot(top[1])
    counts = state["test_counts"]
    prevalence = counts[1] / sum(counts.values())
    ax.axhline(prevalence, color="#666666", linestyle=":", label=f"Low-day share {prevalence:.1%}")
    colors = {"Baseline": "#1f5a8d", "SMOTE": "#a35024"}
    for name, result in state["evaluations"].items():
        ap = result.metrics["Average precision"]
        ax.step(result.recall, result.precision, where="post", color=colors[name],
                label=f"{name} (AP {ap:.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision and recall on later dates",
           xlim=(0, 1.02), ylim=(0, 1.04))
    ax.legend(frameon=False, loc="upper right")

    ax = fig.add_subplot(top[2])
    ax.plot([0, 1], [0, 1], color="#666666", linestyle=":")
    for name, result in state["evaluations"].items():
        auc = result.metrics["ROC AUC"]
        ax.plot(result.false_positive_rate, result.true_positive_rate,
                color=colors[name], label=f"{name} (AUC {auc:.2f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC on later dates", xlim=(0, 1.02), ylim=(0, 1.04))
    ax.legend(frameon=False, loc="lower right")

    # Use one color scale so the counts can be compared between panels.
    vmax = max(result.confusion.max() for result in state["evaluations"].values())
    for slot, (name, result) in enumerate(state["evaluations"].items()):
        ax = fig.add_subplot(bottom[slot])
        ConfusionMatrixDisplay(result.confusion, display_labels=["2,000+", "<2,000"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d",
            im_kw={"vmin": 0, "vmax": vmax},
        )
        ax.set(title=f"{name} at threshold 0.5", xlabel="Predicted rentals",
               ylabel="Actual rentals")

    path = state["output"] / "results.png"
    try:
        fig.savefig(path, dpi=145)
    finally:
        plt.close(fig)
    return {"chart": path}


def run(source: Path = DATA, output: Path = DAY) -> State:
    graph = StateGraph(State)
    graph.add_node("split", split_days)
    graph.add_node("fit", fit_models)
    graph.add_node("evaluate", evaluate_models)
    graph.add_node("plot", save_chart)
    graph.add_edge(START, "split")
    graph.add_edge("split", "fit")
    graph.add_edge("fit", "evaluate")
    graph.add_edge("evaluate", "plot")
    graph.add_edge("plot", END)
    return graph.compile().invoke({"source": source, "output": output})


def print_report(result: State) -> None:
    for name, days in (("Training", result["train"]), ("Test", result["test"])):
        print(f"{name}: {len(days)} days, {days['date'].min().date()} to {days['date'].max().date()}")
    print("\nClass counts in order (2,000 or more, fewer than 2,000)")
    for label, key in (("Training before", "train_counts"), ("Training after", "balanced_counts"),
                       ("Test", "test_counts")):
        counts = result[key]
        print(f"{label}: {counts[0]}, {counts[1]}")
    metrics = pd.DataFrame({name: outcome.metrics for name, outcome in result["evaluations"].items()})
    print("\nMetrics on the same holdout")
    print(metrics.to_string(float_format=lambda value: f"{value:.3f}"))
    for name, outcome in result["evaluations"].items():
        tn, fp, fn, tp = outcome.confusion.ravel()
        print(f"{name}: caught {tp} of {tp + fn} low days, {fp} false alarms, {tn} correct negatives")
    print(f"\nSaved {result['chart'].name}")


if __name__ == "__main__":
    print_report(run())
