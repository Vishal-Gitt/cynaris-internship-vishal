# Week 2 Day 3 — Handling imbalanced data with SMOTE

A low-rental day has fewer than 2,000 Capital Bikeshare rentals. This demonstration uses the 731 daily records already included with Day 2. The three predictors are temperature, humidity, and wind speed. The date defines the split, and rental counts define the label.

The LangGraph workflow separates the first 548 days for training and the last 183 for testing. Both logistic regression pipelines fit their own StandardScaler on the original training rows. SMOTE runs after scaling in one pipeline and generates 370 low-rental examples from training neighbors. Both pipelines predict on the same 183 real test days. [imbalanced-learn guide to avoiding leakage](https://imbalanced-learn.org/stable/common_pitfalls.html)

## Run it

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w2d3\requirements.txt
.\.venv\Scripts\python.exe .\w2d3\smote.py
.\.venv\Scripts\python.exe ".\w2d3\test smote.py" -v
```

The [executed notebook](day%203.ipynb) contains the complete run. The [results chart](results.png) shows the class counts, the precision-recall and ROC curves, and both confusion matrices.

## Results on the later dates

| Data | 2,000 or more rentals | Fewer than 2,000 rentals |
| --- | ---: | ---: |
| Training before SMOTE | 459 | 89 |
| Training after SMOTE | 459 | 459 |
| Test | 174 | 9 |

| Metric | Baseline | SMOTE |
| --- | ---: | ---: |
| Recall | 0.667 | 1.000 |
| Precision | 0.667 | 0.231 |
| F1 | 0.667 | 0.375 |
| Balanced accuracy | 0.825 | 0.914 |
| Average precision | 0.645 | 0.567 |
| ROC AUC | 0.976 | 0.968 |
| False alarms at 0.5 | 3 | 30 |

At the default cutoff, SMOTE found three additional low-rental days and produced 27 additional false alarms. Average precision and ROC AUC also fell. At this cutoff the SMOTE model found more low days, while its overall ranking scores were slightly weaker on this holdout. Nine positive test days make this a small comparison, so the recall will need checking on more dates. For a follow-up, choose an alert threshold on earlier validation dates based on the cost of a missed low-rental day and a false alarm. A forecast issued before a day begins would need weather forecasts available at that time.

## CIA review

I asked CIA to check the fit order and the recall versus false-alarm trade-off. I verified that rental counts are used only for labels and added ROC AUC and the ROC curves alongside average precision and the confusion matrices. Before choosing an operating threshold, I would compare the costs on earlier validation dates and reserve later dates for evaluation.

## Self-review

- [x] Confirmed that all 548 training dates come before the 183 holdout dates.
- [x] Checked that changing held-out features and labels leaves both fitted models unchanged.
- [x] Verified that SMOTE balances the training set and each confusion matrix still counts exactly 183 test days.
- [x] Ran all four tests and saved the notebook with the class counts and plots.

## Data

The experiment reads the [Day 2 CSV](../w2d2/rides.csv), an eight-column extract of Hadi Fanaee-T’s Capital Bikeshare data. The published records informed the exercise threshold of 2,000 rentals. [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset)
