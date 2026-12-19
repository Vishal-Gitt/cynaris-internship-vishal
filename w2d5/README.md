# Week 2 Day 5 — End-to-end preprocessing pipeline

This project combines the Week 2 preprocessing steps into one reusable pipeline on the 1,309 public Titanic passenger records from [Day 1](../w2d1/README.md). A LangGraph `StateGraph` runs data validation, a stratified 75/25 holdout split, 5-fold cross-validation tuning, holdout evaluation against a majority-class baseline, chart generation, and `joblib` export.

## Pipeline architecture

Open [pipeline flow.html](pipeline%20flow.html) in a browser to see the Blueprint workflow diagram showing where the zero-leakage training boundary sits.

Every fitted step lives inside an `imblearn.pipeline.Pipeline` so holdout records only pass through `transform` and `predict`:

| Step | Method | Purpose |
| --- | --- | --- |
| Imputation | `SimpleImputer` | Median for numeric columns (`age`: 263 missing, `fare`: 1 missing), most frequent for `embarked` (2 missing) and `pclass` (0 missing in this extract, guarded for inference). |
| Encoding | `LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder` | Encodes target labels (`died`/`survived`), unordered categories (`sex` with `drop="if_binary"`, `embarked` with `handle_unknown="ignore"`), and ordered `pclass` (`1, 2, 3`; unknown mapped to `-1`). |
| Scaling | `StandardScaler`, `MinMaxScaler`, `RobustScaler` | Compared in 5-fold stratified CV on numeric features only. |
| Selection | `SelectKBest(f_classif, k=6)` | Runs before SMOTE so synthetic samples do not skew ANOVA F-scores. |
| Imbalance handling | `passthrough` vs `SMOTE` | Compared inside training folds only (`k_neighbors=5`, `random_state=42`). |
| Model | `LogisticRegression(max_iter=1000)` | Evaluated with `StratifiedKFold(n_splits=5)` and scored once on the 328-row holdout. |

Note: `w2d1/passengers.csv` contains 195 identical 8-column tuples because name, ticket, and cabin columns were dropped earlier. They are retained rather than silently deleted, since distinct passengers can share those eight fields.

## Results

5-fold CV selected **`MinMaxScaler + SelectKBest(k=6) + Sampling=None`** (refit metric: `roc_auc`):

| Scaler | Sampling | CV ROC AUC | CV F1 | CV Recall | CV Avg Precision |
| --- | --- | ---: | ---: | ---: | ---: |
| MinMaxScaler | None | 0.809 | 0.678 | 0.680 | 0.779 |
| MinMaxScaler | SMOTE | 0.809 | 0.699 | 0.728 | 0.781 |
| StandardScaler | SMOTE | 0.805 | 0.698 | 0.723 | 0.778 |
| RobustScaler | SMOTE | 0.805 | 0.698 | 0.723 | 0.776 |
| StandardScaler | None | 0.805 | 0.676 | 0.675 | 0.776 |
| RobustScaler | None | 0.805 | 0.676 | 0.675 | 0.776 |

Selected top-6 features (ANOVA F-score on the 981 training rows): `sex_male` (352.50), `pclass` (89.54), `fare` (59.78), `embarked_C` (41.09), `embarked_S` (24.50), and `parch` (10.61).

### Holdout comparison (328 untouched rows)

Against a `DummyClassifier(strategy="most_frequent")` baseline (`ROC AUC = 0.500`):

| Model | ROC AUC | Avg Precision | F1 | Recall | Precision | Balanced Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No SMOTE | 0.847 | 0.820 | 0.733 | 0.768 | 0.701 | 0.783 |
| SMOTE | 0.849 | 0.821 | 0.733 | 0.768 | 0.701 | 0.783 |

Confusion matrix for the winning pipeline at threshold 0.5: `TN=162`, `FP=41`, `FN=29`, `TP=96`. While SMOTE improved CV recall (`0.680` to `0.728`) and CV F1 (`0.678` to `0.699`), both models produced identical threshold-0.5 decisions on this holdout. The exported pipeline artifact is saved as `model.joblib` (6,198 bytes).

### Known trade-offs & follow-ups

- Five of the six selected features (`sex_male`, `pclass`, `embarked_C`, `embarked_S`, `parch`) are binary, ordinal, or integer counts. Standard `SMOTE` linearly interpolates between neighbors across all features, producing fractional synthetic values. For mixed tabular data, switching to `SMOTENC` is a cleaner follow-up.
- Using `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` keeps binary `sex` as one ranking column (`sex_male`), which maps any unseen `sex` value to `0.0` (the omitted `"female"` code).
- Using `OrdinalEncoder(..., unknown_value=-1)` maps unseen ticket classes below `0.0` (`pclass=1`), which extrapolates past first class in a linear model.

See [day 5.ipynb](day%205.ipynb) for the executed output and [results.png](results.png) for the summary chart.

## Run in PowerShell

From the repository root (note: run `test pipeline.py` directly, since `unittest discover` skips filenames with spaces):

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w2d5\requirements.txt
.\.venv\Scripts\python.exe .\w2d5\pipeline.py
.\.venv\Scripts\python.exe ".\w2d5\test pipeline.py" -v
```

## Self-review

- [x] Verified stratified 981 / 328 split happens before any preprocessing, selection, or SMOTE fit.
- [x] Verified end-to-end leakage check: mutating holdout features on disk before calling `run()` leaves CV selection, selected features, and predictions unchanged.
- [x] Verified missing values (including `pclass=NaN`) and unseen categories (`pclass=9`, `embarked="Z"`, `sex="other"`) transform and predict cleanly with finite outputs.
- [x] Verified `joblib` round-trip reload matches original holdout probabilities.
- [x] Verified 7/7 tests pass, `day 5.ipynb` is executed, and `pipeline flow.html` passes `diagram-design` geometry and self-checks.
- [x] Reviewed with ECC `code-reviewer` (0 CRITICAL, 0 HIGH; MEDIUM fixes applied/documented).
- [ ] Complete two logged CIA code reviews in Cynaris before committing/pushing.

## Data source

Reuses [w2d1/passengers.csv](../w2d1/passengers.csv), an eight-column extract of the [OpenML Titanic dataset](https://www.openml.org/d/40945).
