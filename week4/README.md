# Week 4 · Titanic evaluation

The random forest led on mean validation ROC-AUC (0.8472). The decision tree had the highest AUC on the 262 holdout rows (0.8573). The recommendation uses the validation scores. The holdout had already been viewed in Week 3.

| Day | Work | Evidence |
| --- | --- | --- |
| 1 | Compare three models on five grouped folds and plot ROC and learning curves. | [Notebook](w4d1/w4d1.ipynb) · [Curves](w4d1/w4d1.png) |
| 2 | Compare grid and random searches, diagnose overfitting and explain the choice of model. | [Notebook](w4d2/w4d2.ipynb) · [Evaluation report](w4d2/Evaluation%20report.md) |
| 3 | Check predictions after reloading the pipeline and clean up the three earlier practice notebooks in place. | [Notebook](w4d3/w4d3.ipynb) · [Errors](w4d3/w4d3.png) · [Practice project](../practice_project/README.md) |
| 4 | Serve the saved Titanic pipeline with FastAPI, Pydantic validation, batch scoring and readiness checks. | [API](w4d4/app.py) · [Notebook](w4d4/w4d4.ipynb) · [Flow](w4d4/api%20flow.html) |

## Reproduce the results

Use the [practice project input instructions](../practice_project/README.md#local-input-and-reproducibility) to check the existing `practice_project/data/titanic.csv`. Use Python 3.14 with the versions in [requirements.txt](requirements.txt). Run each notebook in its own folder or run these commands in PowerShell from `week4`.

```powershell
..\.venv\Scripts\python.exe w4d1\w4d1.py
..\.venv\Scripts\python.exe w4d2\w4d2.py
..\.venv\Scripts\python.exe w4d3\w4d3.py
..\.venv\Scripts\python.exe "test week4.py" -v
..\.venv\Scripts\python.exe w4d4\w4d4.py
..\.venv\Scripts\python.exe "w4d4\test api.py" -v
```

The shared [evaluation code](evaluation.py) uses the Week 3 preprocessing pipeline, seed and split. LangGraph runs fitting and comparison on training data. Each day regenerates its own chart. Day 3 reloads the pipeline in memory, leaving the original saved model in place.

## Self-review

- [x] Checked that identical profiles stay together in both the split and validation folds.
- [x] Recomputed the report rows from the confusion counts and ROC curves.
- [x] Compared nine grid settings with five sampled settings on the same folds.
- [x] Verified labels and probabilities with both joblib and pickle, including missing inputs.
- [x] Ran the three practice notebooks and three Week 4 notebooks from fresh kernels. Only aggregate Week 4 results are included here.
- [x] Served the saved pipeline through FastAPI (`/health`, `/predict`, `/predict/batch`), passed 12 API checks and ran a live local `uvicorn` smoke check.
