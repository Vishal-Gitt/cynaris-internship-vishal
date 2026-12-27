"""Check pipeline serialization and inspect classification errors."""

import pickle
import sys
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import evaluate, p


def check_reload(model, test):
    """Reload only the bytes produced here. Keep the project model intact."""
    buffer = BytesIO()
    joblib.dump(model, buffer, compress=3)
    formats = {
        "joblib (compressed)": (buffer.getvalue(), joblib.load),
        "pickle": (pickle.dumps(model, protocol=5), pickle.load),
    }
    examples = pd.DataFrame(p.SAMPLES)
    missing = examples.copy()
    missing["age"] = np.nan
    missing["embarked"] = pd.NA
    for name, (data, load) in formats.items():
        restored = load(BytesIO(data))
        np.testing.assert_array_equal(restored.classes_, model.classes_)
        assert restored["select"].selected_ == model["select"].selected_
        for inputs in (test, examples, missing):
            np.testing.assert_array_equal(
                restored.predict(inputs), model.predict(inputs)
            )
            np.testing.assert_allclose(
                restored.predict_proba(inputs), model.predict_proba(inputs),
                rtol=0, atol=1e-12,
            )
        print(f"{name} · {len(data):,} bytes · labels and scores matched")
    print(f"Checked {len(test)} rows, two examples and two missing inputs.")


def plot_errors(result):
    name = result["choice"]
    truth = result["truth"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        truth, result["labels"][name], display_labels=["Died", "Survived"],
        cmap="Blues", colorbar=False, ax=axes[0],
    )
    axes[0].set_title(f"{name} · holdout counts")
    for label, scores in result["scores"].items():
        PrecisionRecallDisplay.from_predictions(
            truth, scores, name=label, ax=axes[1]
        )
    axes[1].axhline(truth.mean(), color="#888888", linestyle="--")
    axes[1].set_title("Survival precision and recall")
    axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    return fig


def main():
    result = evaluate()
    model = result["models"][result["choice"]]
    print("Pipeline:", result["choice"])
    print("scikit-learn", sklearn.__version__, "joblib", joblib.__version__)
    check_reload(model, result["test"])
    fig = plot_errors(result)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
