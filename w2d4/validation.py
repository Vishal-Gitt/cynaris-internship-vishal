"""Tune a Bikeshare model with forward-only validation."""
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from langgraph.graph import END, START, StateGraph
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

DAY = Path(__file__).resolve().parent
DATA = DAY.parent / "w2d2" / "rides.csv"
FEATURES = ["temperature", "humidity", "wind", "working_day"]


class State(TypedDict, total=False):
    source: Path
    output: Path
    train: pd.DataFrame
    test: pd.DataFrame
    search: GridSearchCV


def split_dates(state: State) -> dict:
    columns = ["date", "rentals", *FEATURES]
    days = pd.read_csv(state["source"], usecols=columns, parse_dates=["date"]).sort_values("date")
    if days.isna().any().any() or not days["date"].is_unique:
        raise ValueError("Expected one complete record per date.")
    train, test = train_test_split(days, test_size=0.25, shuffle=False)
    return {"train": train, "test": test}


def tune_model(state: State) -> dict:
    train = state["train"]
    # The pipeline fits its scaler separately on the training rows of each fold.
    pipeline = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    search = GridSearchCV(
        pipeline,
        {
            "scale": [StandardScaler(), MinMaxScaler(), RobustScaler()],
            "ridge__alpha": [0.1, 1.0, 10.0, 100.0],
        },
        cv=TimeSeriesSplit(n_splits=5),
        scoring="neg_mean_absolute_error",
        error_score="raise",
    )
    search.fit(train[FEATURES], train["rentals"])
    return {"search": search}


def report_holdout(state: State) -> dict:
    train, test, search = state["train"], state["test"], state["search"]
    print(f"Training: {len(train)} days through {train['date'].max().date()}")
    print(f"Holdout: {len(test)} days from {test['date'].min().date()} through {test['date'].max().date()}")
    print("Expanding-window folds (train days, validation days, validation start):")
    for fold, (prior, later) in enumerate(search.cv.split(train), 1):
        print(f"  {fold}: {len(prior)}, {len(later)}, {train.iloc[later[0]]['date'].date()}")

    params = search.best_params_
    baseline_by_fold = [
        mean_absolute_error(train.iloc[later]["rentals"],
                            [train.iloc[prior]["rentals"].median()] * len(later))
        for prior, later in search.cv.split(train)
    ]
    fold_mae = [-search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(5)]
    print(f"Best CV model: {type(params['scale']).__name__}, alpha={params['ridge__alpha']}")
    print("Selected model fold MAE: " + ", ".join(f"{value:.1f}" for value in fold_mae))
    print(f"Mean CV MAE: {-search.best_score_:.1f}")
    print("Median baseline fold MAE: " + ", ".join(f"{value:.1f}" for value in baseline_by_fold))

    # GridSearchCV refits the winner on all training rows before this first holdout prediction.
    predicted = search.predict(test[FEATURES])
    baseline = DummyRegressor(strategy="median").fit(train[FEATURES], train["rentals"])
    print(f"Holdout Ridge MAE: {mean_absolute_error(test['rentals'], predicted):.1f}")
    print(f"Holdout median baseline MAE: {mean_absolute_error(test['rentals'], baseline.predict(test[FEATURES])):.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 2]})
    axes[0].plot(range(1, 6), fold_mae, "o-", color="#226873", label="Ridge")
    axes[0].plot(range(1, 6), baseline_by_fold, "s--", color="#b85928", label="Median")
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="Validation fold", ylabel="Mean absolute error (rentals)",
                title="Expanding-window validation", xticks=range(1, 6))
    axes[1].plot(test["date"], test["rentals"], color="#24456b", label="Observed")
    axes[1].plot(test["date"], predicted, color="#b85928", alpha=0.85, label="Predicted")
    axes[1].set(title="Later holdout days", ylabel="Daily rentals")
    axes[1].legend(frameon=False)
    axes[1].tick_params(axis="x", labelrotation=20)
    try:
        fig.savefig(state["output"] / "validation.png", dpi=140)
    finally:
        plt.close(fig)
    return {}


def run(source=DATA, output=DAY):
    graph = StateGraph(State)
    graph.add_node("split", split_dates)
    graph.add_node("tune", tune_model)
    graph.add_node("report", report_holdout)
    graph.add_edge(START, "split")
    graph.add_edge("split", "tune")
    graph.add_edge("tune", "report")
    graph.add_edge("report", END)
    return graph.compile().invoke({"source": source, "output": output})


if __name__ == "__main__":
    run()
