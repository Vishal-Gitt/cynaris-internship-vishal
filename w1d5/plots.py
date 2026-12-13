from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from langgraph.graph import END, START, StateGraph


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER.parent / "w1d3" / "clean data.csv"
GROUPS = {
    "EG.ELC.ACCS.ZS": "National",
    "EG.ELC.ACCS.RU.ZS": "Rural",
    "EG.ELC.ACCS.UR.ZS": "Urban",
}
COLORS = {"National": "#3D4F72", "Rural": "#1559A5", "Urban": "#9F4D25"}
STYLES = {"National": "--", "Rural": "-", "Urban": ":"}
PLOT_FILES = ("trend.png", "spread.png", "correlation.png")


class PlotState(TypedDict, total=False):
    source: Path
    output_dir: Path
    data: pd.DataFrame
    yearly: pd.DataFrame
    plots: list[Path]


def load_data(state: PlotState):
    data = pd.read_csv(state["source"])
    data["population"] = data["indicator_code"].map(GROUPS)
    if data.empty or data["population"].isna().any():
        raise ValueError("The CSV needs the expected electricity access indicators.")
    if not data["access_percent"].between(0, 100).all():
        raise ValueError("Electricity access percentages must be between 0 and 100.")

    # Pivot without averaging, so duplicate year and population rows raise an error.
    yearly = data.pivot(index="year", columns="population", values="access_percent")
    yearly = yearly.sort_index().reindex(columns=list(GROUPS.values()))
    if len(yearly.dropna()) < 2:
        raise ValueError("At least two complete years are needed for the comparison.")
    return {"data": data, "yearly": yearly}


def save_plot(figure, path):
    figure.savefig(path, dpi=145, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(figure)
    return path


def trend_chart(yearly, path):
    figure, axis = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    for population in yearly.columns:
        axis.plot(
            yearly.index, yearly[population], label=population,
            color=COLORS[population], linestyle=STYLES[population], linewidth=2.3,
        )
    axis.set(
        title="Electricity access in India",
        xlabel="Year", ylabel="Population with access (%)", ylim=(0, 104),
    )
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE4EE")
    axis.legend(loc="lower right", title="Population", frameon=False)
    aligned = yearly.dropna()
    gap = aligned["Urban"] - aligned["Rural"]
    axis.text(
        0.02, 0.08, f"Urban-rural gap: {gap.iloc[0]:.1f} to {gap.iloc[-1]:.1f} percentage points",
        transform=axis.transAxes, fontsize=10, color="#1A2744",
    )
    return save_plot(figure, path)


def spread_chart(data, path):
    figure, axis = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    order = list(GROUPS.values())
    sns.boxplot(
        data=data, x="population", y="access_percent", hue="population",
        order=order, hue_order=order, palette=COLORS, legend=False, ax=axis,
    )
    counts = data["population"].value_counts()
    labels = [f"{group}\n{counts[group]} years" for group in order]
    axis.set_xticks(range(len(order)), labels)
    axis.set(
        title="Spread of yearly electricity access",
        xlabel="", ylabel="Population with access (%)", ylim=(0, 104),
    )
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE4EE")
    return save_plot(figure, path)


def correlation_chart(yearly, path):
    # Compare the series over the same years and label the result directly.
    aligned = yearly.dropna()
    correlation = aligned.corr(method="pearson")
    figure, axis = plt.subplots(figsize=(6.6, 5.4), layout="constrained")
    sns.heatmap(
        correlation, vmin=-1, vmax=1, center=0, cmap="vlag",
        annot=True, fmt=".4f", square=True, ax=axis,
        cbar_kws={"label": "Pearson r", "shrink": 0.78},
    )
    axis.set_title(f"Correlation across {len(aligned)} common years")
    axis.set(xlabel="", ylabel="")
    axis.tick_params(axis="x", labelrotation=0)
    axis.tick_params(axis="y", labelrotation=0)
    return save_plot(figure, path)


def make_plots(state: PlotState):
    output_dir = state["output_dir"]
    yearly = state["yearly"]
    paths = [
        trend_chart(yearly, output_dir / PLOT_FILES[0]),
        spread_chart(state["data"], output_dir / PLOT_FILES[1]),
        correlation_chart(yearly, output_dir / PLOT_FILES[2]),
    ]
    return {"plots": paths}


def summarize(state: PlotState):
    aligned = state["yearly"].dropna()
    first, last = aligned.iloc[0], aligned.iloc[-1]
    first_gap = first["Urban"] - first["Rural"]
    last_gap = last["Urban"] - last["Rural"]

    print(f"India electricity access: {len(aligned)} complete years, {aligned.index[0]}–{aligned.index[-1]}")
    print(f"Rural access: {first['Rural']:.1f}% to {last['Rural']:.1f}%")
    print(f"Urban–rural gap: {first_gap:.1f} to {last_gap:.1f} percentage points")
    print("\nLatest recorded year (%):")
    print(last.to_string(float_format=lambda value: f"{value:.1f}"))
    print("\nPearson correlations across complete years:")
    print(aligned.corr().to_string(float_format=lambda value: f"{value:.4f}"))
    print("A shared time trend can contribute to high correlations.")
    adjacent = aligned.index.to_series().diff().eq(1)
    changes = aligned.diff().loc[adjacent].dropna()
    if len(changes) >= 2:
        change_correlation = changes["Rural"].corr(changes["Urban"])
        print(f"Rural-urban correlation in annual changes: {change_correlation:.4f} ({len(changes)} pairs)")
    print("\nSaved:", ", ".join(path.name for path in state["plots"]))
    return {"plots": state["plots"]}


def build_workflow():
    graph = StateGraph(PlotState)
    graph.add_node("load", load_data)
    graph.add_node("plot", make_plots)
    graph.add_node("summarize", summarize)
    graph.add_edge(START, "load")
    graph.add_edge("load", "plot")
    graph.add_edge("plot", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


if __name__ == "__main__":
    build_workflow().invoke({"source": SOURCE, "output_dir": FOLDER})
