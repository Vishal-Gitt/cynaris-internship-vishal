"""End-to-end Titanic preprocessing pipeline combining Week 2 techniques."""
from collections import Counter
from pathlib import Path
from typing import TypedDict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from langgraph.graph import END, START, StateGraph
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

DAY = Path(__file__).resolve().parent
DATA = DAY.parent / "w2d1" / "passengers.csv"
TARGET = "survived"
NUMERIC = ["age", "fare", "sibsp", "parch"]
NOMINAL = ["sex", "embarked"]
ORDINAL = ["pclass"]
INPUTS = NUMERIC + NOMINAL + ORDINAL
SEED = 42
TOP_K = 6


class State(TypedDict, total=False):
    source: Path
    output: Path
    data: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    label_encoder: LabelEncoder
    search: GridSearchCV
    comparison_models: dict[str, ImbPipeline]
    selected_features: list[str]
    selected_scores: pd.Series
    holdout_metrics: dict[str, float]
    comparison_metrics: dict[str, dict[str, float]]
    baseline_auc: float
    confusion: np.ndarray
    train_counts: dict[int, int]
    test_counts: dict[int, int]
    duplicate_rows: int
    missing_counts: dict[str, int]
    cv_summary: pd.DataFrame


def build_preprocessor(scaler) -> ColumnTransformer:
    """Impute, encode, and scale raw passenger fields without leaking test stats."""
    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", scaler),
        ]
    )
    # Binary sex uses drop="if_binary" so it keeps one ranking slot (unknown sex maps to 0).
    nominal_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]
    )
    ordinal_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OrdinalEncoder(
                    categories=[[1, 2, 3]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_steps, NUMERIC),
            ("nominal", nominal_steps, NOMINAL),
            ("ordinal", ordinal_steps, ORDINAL),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(scaler=None, sampler="passthrough") -> ImbPipeline:
    """Combine preprocessing, feature selection, optional SMOTE, and classifier."""
    # Feature selection runs before SMOTE so synthetic samples do not skew ANOVA F-scores.
    return ImbPipeline(
        [
            ("prep", build_preprocessor(scaler or StandardScaler())),
            ("select", SelectKBest(score_func=f_classif, k=TOP_K)),
            ("sample", sampler),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )


def load_data(state: State) -> dict:
    data = pd.read_csv(state["source"], usecols=INPUTS + [TARGET])
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Target column 'survived' must contain both 0 and 1 with no missing values.")
    # Identical 8-column rows can represent distinct passengers after name/ticket columns were dropped.
    return {
        "data": data,
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_counts": {col: int(count) for col, count in data.isna().sum().items() if count > 0},
    }


def target_labels(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].map({0: "died", 1: "survived"})


def split_data(state: State) -> dict:
    data = state["data"]
    # Stratified holdout happens before any imputer, encoder, scaler, selector, or SMOTE fit.
    train, test = train_test_split(
        data, test_size=0.25, random_state=SEED, stratify=data[TARGET]
    )
    label_encoder = LabelEncoder()
    label_encoder.fit(target_labels(train))
    return {
        "train": train,
        "test": test,
        "label_encoder": label_encoder,
        "train_counts": dict(Counter(train[TARGET])),
        "test_counts": dict(Counter(test[TARGET])),
    }


def tune_pipeline(state: State) -> dict:
    train = state["train"]
    encoder = state["label_encoder"]
    x_train = train[INPUTS]
    y_train = encoder.transform(target_labels(train))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = {
        "prep__numeric__scale": [StandardScaler(), MinMaxScaler(), RobustScaler()],
        "sample": ["passthrough", SMOTE(random_state=SEED, k_neighbors=5)],
    }
    search = GridSearchCV(
        build_pipeline(),
        param_grid=grid,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "average_precision": "average_precision"},
        refit="roc_auc",
        error_score="raise",
    )
    search.fit(x_train, y_train)
    return {"search": search}


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "ROC AUC": float(roc_auc_score(y_true, y_prob)),
        "Average precision": float(average_precision_score(y_true, y_prob)),
        "F1": float(f1_score(y_true, y_pred)),
        "Recall": float(recall_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def evaluate_holdout(state: State) -> dict:
    train, test, search, encoder = state["train"], state["test"], state["search"], state["label_encoder"]
    x_train, x_test = train[INPUTS], test[INPUTS]
    y_train = encoder.transform(target_labels(train))
    y_test = encoder.transform(target_labels(test))

    # Build a clean summary table of all 5-fold CV candidates.
    rows = []
    for idx, params in enumerate(search.cv_results_["params"]):
        scaler_name = type(params["prep__numeric__scale"]).__name__
        sampling = "SMOTE" if params["sample"] != "passthrough" else "None"
        rows.append(
            {
                "Scaler": scaler_name,
                "Sampling": sampling,
                "CV ROC AUC": float(search.cv_results_["mean_test_roc_auc"][idx]),
                "CV F1": float(search.cv_results_["mean_test_f1"][idx]),
                "CV Recall": float(search.cv_results_["mean_test_recall"][idx]),
                "CV Avg Precision": float(search.cv_results_["mean_test_average_precision"][idx]),
            }
        )
    cv_summary = pd.DataFrame(rows).sort_values("CV ROC AUC", ascending=False).reset_index(drop=True)

    # Compare baseline vs SMOTE using the winning scaler on the same holdout.
    best_scaler = search.best_params_["prep__numeric__scale"]
    comparison_models = {
        "No SMOTE": build_pipeline(scaler=best_scaler, sampler="passthrough").fit(x_train, y_train),
        "SMOTE": build_pipeline(scaler=best_scaler, sampler=SMOTE(random_state=SEED, k_neighbors=5)).fit(x_train, y_train),
    }
    comparison_metrics = {
        name: score_predictions(y_test, model.predict(x_test), model.predict_proba(x_test)[:, 1])
        for name, model in comparison_models.items()
    }

    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    baseline_auc = float(roc_auc_score(y_test, baseline.predict_proba(x_test)[:, 1]))

    best = search.best_estimator_
    prep = best.named_steps["prep"]
    selector = best.named_steps["select"]
    names = prep.get_feature_names_out()
    mask = selector.get_support()
    selected_scores = pd.Series(selector.scores_[mask], index=names[mask]).sort_values(ascending=False)

    y_pred = best.predict(x_test)
    y_prob = best.predict_proba(x_test)[:, 1]
    holdout_metrics = score_predictions(y_test, y_pred, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "cv_summary": cv_summary,
        "comparison_models": comparison_models,
        "comparison_metrics": comparison_metrics,
        "selected_features": list(names[mask]),
        "selected_scores": selected_scores,
        "holdout_metrics": holdout_metrics,
        "baseline_auc": baseline_auc,
        "confusion": cm,
    }


def report_results(state: State) -> dict:
    output = state["output"]
    output.mkdir(parents=True, exist_ok=True)
    search, encoder, test = state["search"], state["label_encoder"], state["test"]
    best_params = search.best_params_
    best_scaler = type(best_params["prep__numeric__scale"]).__name__
    best_sampling = "SMOTE" if best_params["sample"] != "passthrough" else "None"

    model_path = output / "model.joblib"
    joblib.dump(search.best_estimator_, model_path)

    print(f"Dataset rows: {len(state['data'])} (identical 8-column tuples: {state['duplicate_rows']})")
    print(f"Missing counts: {state['missing_counts']}")
    print(f"Train/test split: {len(state['train'])} / {len(state['test'])}")
    print(f"Train class counts: {state['train_counts']} | Test class counts: {state['test_counts']}")
    print(f"Best CV pipeline: {best_scaler} + SelectKBest(k={TOP_K}) + Sampling={best_sampling}")
    print("\n5-Fold CV Summary:")
    print(state["cv_summary"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSelected top-{TOP_K} features (training ANOVA F-score):")
    for feat, score in state["selected_scores"].items():
        print(f"  {feat}: {score:.2f}")
    print(f"\nHoldout metrics (dummy baseline ROC AUC={state['baseline_auc']:.3f}):")
    for metric, val in state["holdout_metrics"].items():
        print(f"  {metric}: {val:.3f}")
    print("\nHoldout comparison (winning scaler, No SMOTE vs SMOTE):")
    print(pd.DataFrame(state["comparison_metrics"]).T.to_string(float_format=lambda v: f"{v:.3f}"))
    tn, fp, fn, tp = state["confusion"].ravel()
    print(f"\nBest pipeline confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Saved fitted pipeline to: {model_path.name} ({model_path.stat().st_size} bytes)")

    y_test = encoder.transform(target_labels(test))
    x_test = test[INPUTS]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), layout="constrained")

    # 1. CV ROC AUC comparison across scalers and sampling.
    pivot = state["cv_summary"].pivot(index="Scaler", columns="Sampling", values="CV ROC AUC")
    pivot.plot(kind="bar", ax=axes[0, 0], color=["#1b4f9c", "#6b7f93"], edgecolor="#1a2744", linewidth=0.6)
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    lo = max(0.0, float(pivot.to_numpy().min()) - 0.05)
    hi = min(1.0, float(pivot.to_numpy().max()) + 0.03)
    axes[0, 0].set(title="5-Fold CV ROC AUC by scaler and sampling", ylabel="Mean ROC AUC", xlabel="")
    axes[0, 0].set_ylim(lo, hi)
    axes[0, 0].tick_params(axis="x", labelrotation=0)
    axes[0, 0].legend(title="Sampling", frameon=False, loc="upper right")

    # 2. Top-K selected features (ANOVA F-score on real training rows).
    ordered = state["selected_scores"].sort_values()
    axes[0, 1].barh(ordered.index, ordered.values, color="#1b4f9c", edgecolor="#1a2744", linewidth=0.6)
    axes[0, 1].set(title=f"Top {TOP_K} training features (ANOVA F-score)", xlabel="F-score")

    # 3. Holdout ROC curves: No SMOTE vs SMOTE with winning scaler.
    for (name, model), color, style in zip(
        state["comparison_models"].items(), ("#1b4f9c", "#b85928"), ("-", "--")
    ):
        probs = model.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = state["comparison_metrics"][name]["ROC AUC"]
        axes[1, 0].plot(fpr, tpr, linestyle=style, color=color, linewidth=1.8, label=f"{name} (AUC {auc:.3f})")
    axes[1, 0].plot([0, 1], [0, 1], ":", color="#4a6285", label="Random")
    axes[1, 0].set(title=f"Holdout ROC curves ({len(test)} passengers)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1, 0].legend(frameon=False, loc="lower right")

    # 4. Holdout confusion matrix for winning pipeline.
    ConfusionMatrixDisplay(
        confusion_matrix=state["confusion"],
        display_labels=["died", "survived"],
    ).plot(ax=axes[1, 1], cmap="Blues", colorbar=False)
    axes[1, 1].set_title(f"Best pipeline confusion matrix ({best_scaler}, {best_sampling})")

    try:
        fig.savefig(output / "results.png", dpi=140)
    finally:
        plt.close(fig)
    return {}


def run(source: Path = DATA, output: Path = DAY) -> State:
    graph = StateGraph(State)
    graph.add_node("load", load_data)
    graph.add_node("split", split_data)
    graph.add_node("tune", tune_pipeline)
    graph.add_node("evaluate", evaluate_holdout)
    graph.add_node("report", report_results)
    graph.add_edge(START, "load")
    graph.add_edge("load", "split")
    graph.add_edge("split", "tune")
    graph.add_edge("tune", "evaluate")
    graph.add_edge("evaluate", "report")
    graph.add_edge("report", END)
    return graph.compile().invoke({"source": source, "output": output})


if __name__ == "__main__":
    run()
