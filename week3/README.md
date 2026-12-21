# Week 3 · ML models

Run these commands from `week3` in PowerShell. The scripts use datasets bundled with scikit-learn.

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe .\w3d1\w3d1.py
..\.venv\Scripts\python.exe 'test week3.py' -v
```

Each daily folder contains its Python script and the chart it produces. [Week 3 notebook](week%203.ipynb) contains the captured output and the chart for each day.

| Day | Experiment | Result |
| --- | --- | --- |
| [1](w3d1/w3d1.py) | Linear regression, Ridge and Lasso on diabetes | Holdout R² was 0.485, 0.488 and 0.496. Mean training-fold RMSE was similar across all three. |
| [2](w3d2/w3d2.py) | Binary and multiclass logistic regression | ROC AUC was 0.961 for the two-feature example. On Iris, softmax scored 0.923 macro F1 and one-vs-rest scored 0.821. |
| [3](w3d3/w3d3.py) | Decision tree and random forest on digits | Holdout macro F1 was 0.819 for the tree and 0.964 for the forest. The training-fold depth sweep shows the tree's training and validation gap. |
| [4](w3d4/w3d4.py) | RBF SVM and KNN on digits | Holdout macro F1 was 0.980 for SVM and 0.964 for KNN. The charts show the mistakes by digit. |
| [5](w3d5/w3d5.py) | Grid search and random search for RBF SVM | Grid search had a slight CV lead, 0.980 to 0.979, and was selected using CV. On the holdout, random search scored 0.982 and grid scored 0.980. |

## Self-review

- [x] Ran all five programs and captured the tables and figures from those runs.
- [x] Checked for disjoint training and holdout rows, RMSE consistency, classifier results and equal tuning budgets in the tests.
- [x] Kept scaling inside pipelines and selected tree depth and SVM settings on training folds. Day 3–5 reuse the same seeded stratified digits split.
- [x] Incorporated CIA feedback by adding training-only CV for Day 1, labeling the binary boundary and positive class for Day 2, and adding the tree depth sweep for Day 3.
- [x] Reviewed what the scores support. Forest importance describes model splits. KNN retains training rows, and SVM prediction depends on the support vectors. The tuning results reflect the chosen search spaces, seed and dataset.

Digits exercises use a shared LangGraph workflow to split, fit and score. The binary classifier uses `1` for malignant and two features so the boundary can be plotted. The Iris exercise uses current scikit-learn multinomial logistic regression and an explicit one-vs-rest wrapper with all four features.
