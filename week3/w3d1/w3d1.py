"""Fit and compare three linear regressors on the real diabetes dataset."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Make the shared Week 3 helpers available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import SEED, plt, save_chart


def main():
    x, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=SEED)
    regressors = {
        "Linear regression": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=1, max_iter=10000),
    }
    coefficients, scores, cv_scores = {}, {}, {}
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained", sharex="row")
    for column, (name, regressor) in enumerate(regressors.items()):
        # Each fold fits its own scaler. The holdout stays outside CV.
        model = make_pipeline(StandardScaler(), regressor)
        fold_scores = -cross_val_score(
            model, x_train, y_train, cv=cv, scoring="neg_root_mean_squared_error",
        )
        cv_scores[name] = (fold_scores.mean(), fold_scores.std())
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        mse = mean_squared_error(y_test, predicted)
        scores[name] = (mse, mse**0.5, mean_absolute_error(y_test, predicted), r2_score(y_test, predicted))
        coefficients[name] = pd.Series(regressor.coef_, index=x.columns)
        fit, residual = axes[:, column]
        fit.scatter(y_test, predicted, s=13, alpha=.65, color="#176b78")
        fit.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--", color="#555")
        fit.set(title=name, xlabel="Observed", ylabel="Predicted")
        residual.scatter(predicted, y_test - predicted, s=13, alpha=.65, color="#a34e24")
        residual.axhline(0, linestyle="--", color="#555")
        residual.set(xlabel="Predicted", ylabel="Observed minus predicted")
    print("Coefficients per training standard deviation")
    print(pd.DataFrame(coefficients).round(3).to_string())
    table = pd.DataFrame.from_dict(scores, orient="index", columns=["MSE", "RMSE", "MAE", "R²"])
    print("Holdout metrics")
    print(table.round(3).to_string())
    print("Five-fold CV RMSE on training rows")
    print(pd.DataFrame.from_dict(cv_scores, orient="index", columns=["Mean", "Std"]).round(3))
    save_chart(fig, __file__)
    return table


if __name__ == "__main__":
    main()
