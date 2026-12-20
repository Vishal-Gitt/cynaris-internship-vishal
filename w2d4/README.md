# Week 2 Day 4 — Train/test split and cross-validation

I reused the [Day 2 Bikeshare data](../w2d2/rides.csv). The last 183 days form the holdout. A LangGraph workflow tunes Ridge on the first 548 days with five expanding validation windows. It compares StandardScaler, MinMaxScaler, and RobustScaler at four Ridge alpha values. Fitting the scaler inside the pipeline keeps each validation window out of the fit. [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

## Results

StandardScaler with alpha 0.1 gave the lowest mean validation MAE, **1,286.1 rentals**. On the holdout, its MAE was **1,877.5**, compared with **2,369.6** for the training-median baseline. Ridge beat the median baseline in three of five folds. The validation windows cover different dates and growing training sets, so their errors vary. A forecast prepared in advance would require forecast weather inputs.

After CIA’s two reviews, I added a median baseline fitted separately within each validation fold. The [executed notebook](day%204.ipynb) reports every fold and shows the [validation and holdout chart](validation.png).

## Run in PowerShell

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w2d4\requirements.txt
.\.venv\Scripts\python.exe .\w2d4\validation.py
.\.venv\Scripts\python.exe ".\w2d4\test validation.py" -v
```

## Self-review

- [x] Confirmed all validation dates follow their corresponding training dates.
- [x] Confirmed that changing the holdout does not alter tuning or fitted predictions.
- [x] Compared the selected model with a training-only median baseline in each fold and on the holdout.
- [x] Ran four tests and saved the notebook output.
