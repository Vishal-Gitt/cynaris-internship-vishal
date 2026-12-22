"""Shared Titanic data, transformations, training and inference for Weeks 1–3."""
from pathlib import Path
import warnings

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "titanic_model.pkl"
SEED = 42
RAW = ["pclass", "age", "sibsp", "parch", "fare", "sex", "embarked"]
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare", "family_size"]
SAMPLES = [
    dict(pclass=1, age=32, sibsp=0, parch=0, fare=80, sex="female", embarked="C"),
    dict(pclass=3, age=24, sibsp=1, parch=0, fare=9, sex="male", embarked="S"),
]


def load():
    frame = pd.read_csv(ROOT / "data" / "titanic.csv")
    if set(frame.survived.unique()) != {0, 1}:
        raise ValueError("Expected a complete binary survival target")
    return frame


def profiles(X):
    # Keep identical observed inputs together even if their outcomes differ.
    return X.groupby(RAW, dropna=False).ngroup()


def folds(X, y):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(cv.split(X, y, groups=profiles(X)))


def split(frame):
    X, y = frame.drop(columns="survived"), frame.survived
    train, test = folds(X, y)[0]
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


class Cleaner(TransformerMixin, BaseEstimator):
    """Learn sparse columns and filling values only from the rows supplied to fit."""

    def fit(self, X, y=None):
        self.keep_ = X.columns[X.isna().mean() <= 0.40].tolist()
        numeric = X.select_dtypes(include="number").columns
        self.fill_ = {c: X[c].median() if c in numeric else X[c].mode().iloc[0]
                      for c in self.keep_}
        return self

    def transform(self, X):
        return X.loc[:, self.keep_].fillna(self.fill_)


def engineer(X):
    return X.assign(family_size=1 + X.sibsp + X.parch)


class CategoryEncoder(TransformerMixin, BaseEstimator):
    """Keep reference coding for known values, using training proportions for novel ones."""

    def fit(self, X, y=None):
        self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        full = self.onehot_.fit_transform(X)
        self.rates_ = full.mean(axis=0)
        self.blocks_ = {}
        start = 0
        for column, values in zip(X.columns, self.onehot_.categories_):
            self.blocks_[column] = slice(start, start + len(values))
            start += len(values)
        # Remove reference columns only after detecting unknowns in the full blocks.
        self.keep_ = [i for block in self.blocks_.values()
                      for i in range(block.start + 1, block.stop)]
        return self

    def get_feature_names_out(self, input_features=None):
        return self.onehot_.get_feature_names_out(input_features)[self.keep_]

    def transform(self, X):
        full = self.onehot_.transform(X)
        for column, block in self.blocks_.items():
            unknown = full[:, block].sum(axis=1) == 0
            if unknown.any():
                warnings.warn(f"Unseen {column} in {unknown.sum()} row(s). "
                              "Using training proportions. Interpret predictions cautiously.",
                              UserWarning, stacklevel=2)
                full[unknown, block] = self.rates_[block]
        return full[:, self.keep_]


def encoder():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", CategoryEncoder(), ["sex", "embarked"]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


class SelectFeatures(TransformerMixin, BaseEstimator):
    """Keep the stronger target association from each redundant pair."""

    def __init__(self, threshold=0.8):
        self.threshold = threshold

    def fit(self, X, y):
        self.scores_ = X.corrwith(y).fillna(0)
        corr = X.corr().abs()
        self.selected_ = []
        for name in self.scores_.abs().sort_values(ascending=False).index:
            if not (corr.loc[name, self.selected_] > self.threshold).any():
                self.selected_.append(name)
        return self

    def transform(self, X):
        return X.loc[:, self.selected_]


def preprocessing():
    return Pipeline([
        ("clean", Cleaner()),
        ("family", FunctionTransformer(engineer)),
        ("encode", encoder()),
        ("select", SelectFeatures()),
    ])


def search_models(X, y):
    # Each candidate re-learns even the supervised column selection in every fold.
    steps = preprocessing().steps + [("model", LogisticRegression(max_iter=1000))]
    grid = [
        {"model__alpha": [10, 1, 0.1]},
        {"model": [DecisionTreeClassifier(random_state=SEED)],
         "model__max_depth": [2, 4, 6]},
        {"model": [RandomForestClassifier(n_estimators=100, random_state=SEED)],
         "model__max_depth": [4, 8, None]},
    ]
    return GridSearchCV(Pipeline(steps), grid, scoring="accuracy", cv=folds(X, y),
                        return_train_score=True, error_score="raise").fit(X, y)


def comparison(search):
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        model = params.get("model", LogisticRegression())
        setting = next(k for k in params if k.startswith("model__"))
        rows.append({"model": type(model).__name__,
                     "setting": f"{setting[7:]}={params[setting]}",
                     "train": results["mean_train_score"][i],
                     **{f"fold {j+1}": results[f"split{j}_test_score"][i] for j in range(5)},
                     "mean": results["mean_test_score"][i],
                     "std": results["std_test_score"][i]})
    return pd.DataFrame(rows)


def best_by_type(search, table, X, y):
    from sklearn.base import clone
    models = {}
    for name, group in table.groupby("model"):
        params = search.cv_results_["params"][group["mean"].idxmax()]
        candidate = clone(search.estimator).set_params(**params)
        models[name] = clone(candidate).fit(X, y)
    return models


def predict(passengers, path=MODEL):
    """Use only a trusted local joblib file. Return one binary label per record."""
    X = pd.DataFrame(passengers)
    missing = set(RAW) - set(X)
    if missing or X.empty:
        raise ValueError(f"Expected passenger records with fields {RAW}")
    return joblib.load(path).predict(X[RAW])
