"""Encode, scale, and rank Titanic passenger features."""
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
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

DAY = Path(__file__).resolve().parent
TARGET = "survived"
NUMERIC = ["age", "fare", "sibsp", "parch"]
NOMINAL = ["sex", "embarked"]
INPUTS = NUMERIC + NOMINAL + ["pclass"]
FEATURE_CONTEXT = {
    "age": "Age can distinguish children from adults.",
    "fare": "Fare can reflect ticket prices and travel class.",
    "sibsp": "The count captures siblings or spouses travelling together.",
    "parch": "The count captures parents or children travelling together.",
    "sex_male": "Recorded sex can reflect differences in evacuation priority.",
    "embarked_C": "Cherbourg boarding can reflect differences in passenger mix.",
    "embarked_Q": "Queenstown boarding can reflect differences in passenger mix.",
    "embarked_S": "Southampton boarding can reflect differences in passenger mix.",
    "pclass": "Ticket class can reflect accommodation and access to upper decks.",
}


class State(TypedDict, total=False):
    source: Path
    output: Path
    data: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    ranked: pd.DataFrame
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    labels: dict[str, int]
    scaling: dict[str, np.ndarray]
    chart: Path


def load_data(state: State) -> dict:
    data = pd.read_csv(state["source"], usecols=INPUTS + [TARGET])
    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Survival must contain both 0 and 1 with no missing labels.")
    return {"data": data}


def split_rows(state: State) -> dict:
    data = state["data"]
    # Split before fitting any encoder, imputer, scaler, or feature selector.
    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data[TARGET]
    )
    return {"train": train, "test": test}


def build_preprocessor() -> ColumnTransformer:
    # Binary sex keeps one indicator, avoiding two equivalent entries in the ranking.
    nominal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("nominal", nominal, NOMINAL),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[[1, 2, 3]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["pclass"],
            ),
        ],
        verbose_feature_names_out=False,
    )


def scale_distributions(train: pd.DataFrame) -> dict[str, np.ndarray]:
    # Compare identical training rows on each scale. Fill missing values once.
    original = SimpleImputer(strategy="median").fit_transform(train[["age", "fare"]])
    distributions = {"Before scaling": original}
    for scaler in (StandardScaler(), MinMaxScaler(), RobustScaler()):
        distributions[type(scaler).__name__] = scaler.fit_transform(original)
    return distributions


def prepare(state: State) -> dict:
    train, test = state["train"], state["test"]
    label_encoder = LabelEncoder()
    target = train[TARGET].map({0: "died", 1: "survived"})
    y_train = label_encoder.fit_transform(target)

    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(train[INPUTS])
    x_test = preprocessor.transform(test[INPUTS])
    feature_names = preprocessor.get_feature_names_out()

    # Rank feature columns by their training-set association with survival.
    selector = SelectKBest(score_func=f_classif, k=5).fit(x_train, y_train)
    selected = selector.get_support()
    ranked = (
        pd.DataFrame({"feature": feature_names[selected], "F score": selector.scores_[selected]})
        .sort_values("F score", ascending=False)
        .reset_index(drop=True)
    )
    ranked["why it matters"] = ranked["feature"].map(FEATURE_CONTEXT)
    return {
        "ranked": ranked,
        "train_shape": selector.transform(x_train).shape,
        "test_shape": selector.transform(x_test).shape,
        "labels": {label: index for index, label in enumerate(label_encoder.classes_)},
        "scaling": scale_distributions(train),
    }


def save_chart(state: State) -> dict:
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey="row", layout="constrained")
    colors = ["#414e63", "#1d5f9e", "#167e72", "#9b5425"]
    for column, (title, values) in enumerate(state["scaling"].items()):
        for row, label in enumerate(("Age", "Fare")):
            ax = axes[row, column]
            ax.hist(values[:, row], bins=28, color=colors[column])
            ax.set_xlabel(f"{label}", labelpad=4)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, fontsize=11)
            if column == 0:
                ax.set_ylabel("Passengers")
    fig.suptitle("Titanic passenger age and fare before and after scaling", fontsize=16)
    chart = state["output"] / "scaling.png"
    try:
        fig.savefig(chart, dpi=145)
    finally:
        plt.close(fig)
    return {"chart": chart}


def run(source: Path = DAY / "passengers.csv", output: Path = DAY) -> State:
    workflow = StateGraph(State)
    workflow.add_node("load", load_data)
    workflow.add_node("split", split_rows)
    workflow.add_node("prepare", prepare)
    workflow.add_node("plot", save_chart)
    workflow.add_edge(START, "load")
    workflow.add_edge("load", "split")
    workflow.add_edge("split", "prepare")
    workflow.add_edge("prepare", "plot")
    workflow.add_edge("plot", END)
    return workflow.compile().invoke({"source": source, "output": output})


def print_report(result: State) -> None:
    print(f"Passenger records: {len(result['data']):,}")
    print(f"LabelEncoder: {result['labels']}")
    print("OrdinalEncoder: first class = 0, second class = 1, third class = 2")
    print("OneHotEncoder: recorded sex and ports of embarkation")
    print(f"Selected matrices: train {result['train_shape']}, test {result['test_shape']}")
    print("\nTop five features (ANOVA F scores, training data only):")
    print(result["ranked"].to_string(index=False, float_format=lambda score: f"{score:.2f}"))
    print(f"\nSaved {result['chart'].name}")


if __name__ == "__main__":
    print_report(run())
