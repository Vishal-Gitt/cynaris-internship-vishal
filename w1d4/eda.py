from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from langgraph.graph import END, START, StateGraph


FOLDER = Path(__file__).resolve().parent
LABELS = {
    "pclass": "Class",
    "survived": "Survived",
    "age": "Age",
    "sibsp": "Siblings / spouses",
    "parch": "Parents / children",
    "fare": "Fare",
}


class AnalysisState(TypedDict, total=False):
    data: pd.DataFrame
    observations: list[str]
    plots: list[Path]


def load_data(state: AnalysisState):
    return {"data": pd.read_csv(FOLDER / "titanic.csv")}


def inspect_data(state: AnalysisState):
    data = state["data"]
    print("Dataset shape:", data.shape)
    print("\nColumn information:")
    data.info()
    print("\nNumeric summary:")
    print(data.describe().round(2).to_string())
    print("\nMissing values by column:")
    missing = data.isnull().sum()
    print(missing.to_string())

    # Keep each claim tied to a calculation on the loaded passenger records.
    third_class_count = data["pclass"].eq(3).sum()
    survival = data.groupby("pclass")["survived"].mean()
    top_place = data["home_destination"].value_counts().index[0]
    top_place_count = data["home_destination"].eq(top_place).sum()
    observations = [
        f"Third class has {third_class_count:,} of {len(data):,} records.",
        f"Survival was {survival.loc[1]:.1%} in first class and {survival.loc[3]:.1%} in third class.",
        f"Age is missing for {missing['age']:,} passengers and cabin for {missing['cabin']:,}.",
        f"Fare has a median of {data['fare'].median():.2f}, a mean of {data['fare'].mean():.2f}, and a maximum of {data['fare'].max():.2f}.",
        f"{top_place} is the most common recorded home or destination, with {top_place_count} entries.",
    ]
    print("\nFive observations:")
    for number, observation in enumerate(observations, start=1):
        print(f"{number}. {observation}")
    return {"observations": observations}


def save_plot(figure, name):
    path = FOLDER / name
    figure.savefig(path, dpi=130, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(figure)
    return path


def plot_distributions(numeric):
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    figure.suptitle("Titanic passenger distributions", fontsize=18, fontweight="bold")

    for axis, column in zip(axes.flat, numeric.columns, strict=True):
        observed = numeric[column].dropna()
        if pd.api.types.is_integer_dtype(observed):
            counts = observed.value_counts().sort_index()
            axis.bar(counts.index, counts, color="#117B83")
            axis.set_xticks(counts.index)
        else:
            axis.hist(observed, bins=20, color="#117B83", edgecolor="white")

        axis.set_xlabel(LABELS[column])
        axis.set_ylabel("Passengers")
        axis.set_title(f"{LABELS[column]}  |  n = {len(observed):,}", loc="left")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E6EEF0")
    return save_plot(figure, "distributions.png")


def plot_correlation(numeric):
    # Use pairwise complete rows, keeping missing values out of each estimate.
    correlation = numeric.corr(method="pearson")
    figure, axis = plt.subplots(figsize=(8.2, 6.9), layout="constrained")
    figure.suptitle("Pearson correlation", fontsize=18, fontweight="bold")
    heatmap = axis.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [LABELS[column] for column in correlation.columns]
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = correlation.iat[row, column]
            axis.text(
                column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) >= 0.55 else "#18232D",
            )
    figure.colorbar(heatmap, ax=axis, shrink=0.82, label="Pearson r")
    return save_plot(figure, "correlation.png")


def plot_places(data):
    # Rank reported labels as recorded and show missing entries separately.
    counts = data["home_destination"].value_counts().head(10).sort_values()
    missing = data["home_destination"].isna().sum()
    figure, axis = plt.subplots(figsize=(9, 5.2), layout="constrained")
    figure.suptitle("Top 10 recorded homes or destinations", fontsize=17, fontweight="bold")
    axis.set_title(
        f"{missing:,} of {len(data):,} records ({missing / len(data):.1%}) have no location label",
        loc="left",
    )
    axis.barh(counts.index, counts, color="#117B83")
    axis.set_xlabel("Passenger records")
    axis.set_xlim(0, counts.max() * 1.15)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#E6EEF0")
    return save_plot(figure, "top places.png")


def make_plots(state: AnalysisState):
    data = state["data"]
    numeric = data.select_dtypes(include="number")
    paths = [plot_distributions(numeric), plot_correlation(numeric), plot_places(data)]
    print("\nPlots saved:")
    for path in paths:
        print(path.name)
    return {"plots": paths}


def build_workflow():
    graph = StateGraph(AnalysisState)
    graph.add_node("load", load_data)
    graph.add_node("inspect", inspect_data)
    graph.add_node("plot", make_plots)
    graph.add_edge(START, "load")
    graph.add_edge("load", "inspect")
    graph.add_edge("inspect", "plot")
    graph.add_edge("plot", END)
    return graph.compile()


if __name__ == "__main__":
    build_workflow().invoke({})
