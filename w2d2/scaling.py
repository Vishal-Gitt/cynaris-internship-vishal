"""Compare feature scalers on daily Capital Bikeshare rentals."""
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

DAY = Path(__file__).resolve().parent
THRESHOLD = 4500
NUMERIC = ["temperature", "humidity", "wind"]
NOMINAL = ["season", "working_day"]
FEATURES = NUMERIC + NOMINAL + ["weather"]
SCALERS = (StandardScaler, MinMaxScaler, RobustScaler)
SEASONS = {1: "winter", 2: "spring", 3: "summer", 4: "autumn"}
FEATURE_REASONS = {
    "temperature": "Warmer or colder conditions change how comfortable outdoor riding is.",
    "humidity": "Humid conditions can make riding less comfortable.",
    "wind": "Wind can make a trip harder or less comfortable.",
    "working_day_0": "Weekend and holiday travel can differ from weekday commuting.",
    "working_day_1": "Workday commuting can add recurring trips.",
    "season_winter": "Winter riding can differ because of cold weather and shorter daylight.",
    "season_spring": "Spring brings changing weather and more daylight.",
    "season_summer": "Summer patterns can reflect warmer weather and recreation.",
    "season_autumn": "Autumn has different temperatures, daylight, and travel patterns.",
    "weather": "Mist or precipitation can reduce the appeal of riding.",
}


class State(TypedDict, total=False):
    source: Path
    output: Path
    train: pd.DataFrame
    test: pd.DataFrame
    labels: dict[str, int]
    high_share: tuple[float, float]
    scores: dict[str, pd.Series]
    scaled: dict[str, np.ndarray]
    selected: dict[str, tuple[int, int]]
    stress: pd.DataFrame
    chart: Path


def split_days(state: State) -> dict:
    data = pd.read_csv(state["source"], parse_dates=["date"]).sort_values("date")
    if data["date"].duplicated().any() or data[["date", *FEATURES, "rentals"]].isna().any().any():
        raise ValueError("Bike records require one complete row per date.")
    data["season"] = data["season"].map(SEASONS)
    if data["season"].isna().any():
        raise ValueError("Unrecognised season code in rides.csv.")
    # The latest 25% of dates are held out before any fitted transformation.
    cut = len(data) * 3 // 4
    return {"train": data.iloc[:cut], "test": data.iloc[cut:]}


def build_preprocessor(scaler) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("scaled", scaler, NUMERIC),
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL),
            (
                "weather",
                OrdinalEncoder(categories=[[1, 2, 3, 4]], handle_unknown="use_encoded_value",
                               unknown_value=-1),
                ["weather"],
            ),
        ],
        verbose_feature_names_out=False,
    )


def compare_scalers(state: State) -> dict:
    train, test = state["train"], state["test"]
    high_train = train["rentals"].ge(THRESHOLD)
    high_test = test["rentals"].ge(THRESHOLD)
    labels = LabelEncoder()
    y_train = labels.fit_transform(np.where(high_train, "high demand", "below threshold"))
    if len(labels.classes_) != 2:
        raise ValueError("The training dates must contain both demand groups.")

    scores = {}
    selected = {}
    scaled = {"Before scaling": train[NUMERIC].to_numpy()}
    for scaler_type in SCALERS:
        name = scaler_type.__name__
        preprocessor = build_preprocessor(scaler_type())
        x_train = preprocessor.fit_transform(train[FEATURES])
        x_test = preprocessor.transform(test[FEATURES])
        # Rental counts and their component totals never enter the feature matrix.
        selector = SelectKBest(f_classif, k=5)
        selector.fit(x_train, y_train)
        mask = selector.get_support()
        names = preprocessor.get_feature_names_out()
        scores[name] = pd.Series(selector.scores_[mask], index=names[mask]).sort_values(ascending=False)
        selected[name] = (selector.transform(x_train).shape[1], selector.transform(x_test).shape[1])
        scaled[name] = x_train[:, : len(NUMERIC)]

    return {
        "labels": {str(label): index for index, label in enumerate(labels.classes_)},
        "high_share": (float(high_train.mean()), float(high_test.mean())),
        "scores": scores,
        "scaled": scaled,
        "selected": selected,
        "stress": test_wind_outlier(train[["wind"]].to_numpy()),
    }


def test_wind_outlier(wind: np.ndarray) -> pd.DataFrame:
    # One deliberately extreme synthetic reading, kept out of the exercise data.
    with_outlier = np.vstack([wind, [1.5]])
    rows = []
    for scaler_type, spread_name, attribute in (
        (StandardScaler, "Standard deviation", "scale_"),
        (MinMaxScaler, "Range", "data_range_"),
        (RobustScaler, "Interquartile range", "scale_"),
    ):
        before = float(getattr(scaler_type().fit(wind), attribute)[0])
        after = float(getattr(scaler_type().fit(with_outlier), attribute)[0])
        rows.append((scaler_type.__name__, spread_name, before, after, (after / before - 1) * 100))
    return pd.DataFrame(rows, columns=["scaler", "learned spread", "before", "after", "change (%)"])


def save_chart(state: State) -> dict:
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), sharey="row", layout="constrained")
    colors = ["#465770", "#1D5B94", "#007C70", "#985325"]
    for column, (name, matrix) in enumerate(state["scaled"].items()):
        for row, label in enumerate(("Temperature", "Humidity", "Wind speed")):
            ax = axes[row, column]
            ax.hist(matrix[:, row], bins=22, color=colors[column])
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            if column == 0:
                ax.set_ylabel(f"{label}\nDays")
            if row == 0:
                ax.set_title(name, fontsize=11)
            if row == 2:
                ax.set_xlabel("Source units" if column == 0 else "Scaled units")
    fig.suptitle("Capital Bikeshare weather features before and after scaling", fontsize=16)
    chart = state["output"] / "scaling.png"
    try:
        fig.savefig(chart, dpi=145)
    finally:
        plt.close(fig)
    return {"chart": chart}


def run(source: Path = DAY / "rides.csv", output: Path = DAY) -> State:
    graph = StateGraph(State)
    graph.add_node("split_dates", split_days)
    graph.add_node("compare", compare_scalers)
    graph.add_node("plot", save_chart)
    graph.add_edge(START, "split_dates")
    graph.add_edge("split_dates", "compare")
    graph.add_edge("compare", "plot")
    graph.add_edge("plot", END)
    return graph.compile().invoke({"source": source, "output": output})


def print_report(result: State) -> None:
    for label in ("train", "test"):
        dates = result[label]["date"]
        print(f"{label.title()}: {len(dates)} days, {dates.min().date()} through {dates.max().date()}")
    train_high, test_high = result["high_share"]
    print(f"At least {THRESHOLD:,} rentals: {train_high:.1%} of train, {test_high:.1%} of test")
    print(f"LabelEncoder: {result['labels']}")
    print("Top five for each scaler (ANOVA F scores on training dates):")
    rankings = pd.DataFrame(result["scores"])
    rankings["reason"] = rankings.index.map(FEATURE_REASONS)
    print(rankings.to_string(float_format=lambda value: f"{value:.2f}"))
    print(f"Selected columns for each scaler (train, test): {result['selected']}")
    print("\nEffect of adding one synthetic wind reading of 1.5:")
    print(result["stress"].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved {result['chart'].name}")


if __name__ == "__main__":
    print_report(run())
