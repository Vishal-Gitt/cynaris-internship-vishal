"""Evaluate scaled SVM and KNN on the same digits holdout."""
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models import compare, plt, save_chart


def svm_pipeline():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf"))


def main():
    result = compare({
        "RBF SVM": svm_pipeline(),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    })
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for ax, (name, model) in zip(axes, result["models"].items()):
        ConfusionMatrixDisplay.from_predictions(
            result["y_test"], model.predict(result["x_test"]),
            ax=ax, cmap="Blues", colorbar=False, im_kw={"vmin": 0, "vmax": 50},
        )
        ax.set_title(name)
    save_chart(fig, "w3d4.png")
    return result


if __name__ == "__main__":
    main()
