"""Evaluate binary logistic regression and compare two multiclass strategies."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Make the shared Week 3 helpers available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import SEED, plt, save_chart


def split(x, y):
    return train_test_split(x, y, test_size=0.25, stratify=y, random_state=SEED)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=2000))


def main():
    x, labels = load_breast_cancer(return_X_y=True, as_frame=True)
    # Two inputs make the binary decision boundary visible on a flat plot.
    columns = ["mean radius", "mean texture"]
    x_train, x_test, y_train, y_test = split(x[columns], 1 - labels)
    model = logistic().fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    prediction = model.predict(x_test)
    estimator = model[-1]
    print("Binary coefficients:", dict(zip(columns, estimator.coef_[0].round(3).tolist())))
    print(f"Intercept: {estimator.intercept_[0]:.3f}")
    binary = {
        "Accuracy": accuracy_score(y_test, prediction),
        "Precision": precision_score(y_test, prediction),
        "Recall": recall_score(y_test, prediction),
        "F1": f1_score(y_test, prediction),
        "ROC AUC": roc_auc_score(y_test, scores),
    }
    print(pd.Series(binary).round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    matrix = ConfusionMatrixDisplay.from_predictions(
        y_test, prediction, display_labels=["Benign", "Malignant"],
        cmap="Blues", colorbar=False, ax=axes[0],
    )
    print("Confusion matrix (benign, malignant):", matrix.confusion_matrix.tolist())
    axes[0].set_title("Binary holdout")
    fpr, tpr, _ = roc_curve(y_test, scores)
    axes[1].plot(fpr, tpr, color="#176b78", label=f"AUC {binary['ROC AUC']:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="#777")
    axes[1].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].legend(frameon=False)

    u, v = (np.linspace(x_test[c].min(), x_test[c].max(), 100) for c in columns)
    uu, vv = np.meshgrid(u, v)
    grid = pd.DataFrame({columns[0]: uu.ravel(), columns[1]: vv.ravel()})
    probability = model.predict_proba(grid)[:, 1].reshape(uu.shape)
    axes[2].contour(uu, vv, probability, levels=[.5], colors="#222")
    for target, name, color in ((0, "Benign", "#176b78"), (1, "Malignant", "#a34e24")):
        points = x_test.loc[y_test == target]
        axes[2].scatter(points[columns[0]], points[columns[1]], color=color,
                        s=13, alpha=.75, label=name)
    axes[2].legend(frameon=False)
    axes[2].set(title="Decision boundary at 0.5", xlabel="Mean radius", ylabel="Mean texture")
    save_chart(fig, __file__)

    iris_x, iris_y = load_iris(return_X_y=True, as_frame=True)
    a, b, train_label, test_label = split(iris_x, iris_y)
    metrics = {}
    # lbfgs uses multinomial loss by default on three classes in current scikit-learn.
    for name, classifier in (("One-vs-rest", OneVsRestClassifier(logistic())), ("Softmax", logistic())):
        guess = classifier.fit(a, train_label).predict(b)
        metrics[name] = accuracy_score(test_label, guess), f1_score(test_label, guess, average="macro")
    table = pd.DataFrame.from_dict(metrics, orient="index", columns=["Accuracy", "Macro F1"])
    print("Iris holdout\n" + table.round(3).to_string())
    return binary, table


if __name__ == "__main__":
    main()
