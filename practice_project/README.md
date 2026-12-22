# Titanic survival · AI/ML Practice Project 1

This folder covers the first three weeks of the [Cynaris practice project](https://cynarissolutions.com/candidate/project/my-project). Each notebook follows the five daily project tasks. The separate lesson exercises remain in their original folders.

## Run locally

The notebooks ran on Windows with Python 3.14.6. The project uses seed 42 for the grouped train/test split, the five validation folds, the decision tree and the random forest.

### Week 3 model

[titanic_model.pkl](titanic_model.pkl) contains the fitted preprocessing steps and the depth-8 random forest. With the matching [practice.py](practice.py) and [recorded versions](requirements.txt), the two example predictions work without the source CSV. Run this from the practice folder.

```powershell
python -B -c "from practice import SAMPLES, predict; print(predict(SAMPLES))"
```

Only load a trusted joblib file. The SHA-256 of the tested artifact is `abc96cd997b950fdb91ee1eb36d87fd58de88035cc2ca3dd5c8e26efe486fc8a`.

### Local input and reproducibility

The repository includes the fitted model. The source CSV, cleaned export, saved notebook outputs and machine-specific handoff stay outside this practice branch. The original local run used a ten-column extract from the Week 1 lesson. To reproduce that run, place the existing authorized [Week 1 lesson extract](https://github.com/Vishal-Gitt/cynaris-internship-vishal/blob/638e9613c56be79c9483120e900eae5544277deb/w1d4/titanic.csv) at `practice_project/data/titanic.csv`.

The input has 1,309 passenger rows. Its columns are pclass, survived, age, sibsp, parch, fare, sex, embarked, cabin and home_destination. The SHA-256 of the exact local file is `bd010bd2ea79957e704489f423f6326422e0362810b37265dc14f5bc844867ad`.

The lesson attributes the extract to Frank E. Harrell Jr. and Thomas Cason, Vanderbilt Biostatistics, [OpenML Titanic 40945, version 1](https://www.openml.org/d/40945). The [OpenML metadata](https://www.openml.org/api/v1/json/data/40945) lists the licence as “Public”. Explicit redistribution terms for this extract remain unverified. Keep passenger records, generated data and rendered notebook outputs local pending clarification.

Use this folder as the working directory with the existing Python kernel and [recorded versions](requirements.txt). Run each notebook from the first cell and save it with outputs locally. Week 2 reconstructs the cleaned export. Week 3 trains and saves the complete fitted pipeline. The tests check those generated files and the saved notebook outputs, so run them after completing all three notebooks. The reported metrics come from the local run.

The logistic regression grid uses `model__alpha`. The prefix refers to the pipeline step named `model`. In [scikit-learn 1.10.0](https://scikit-learn.org/1.10/modules/generated/sklearn.linear_model.LogisticRegression.html), `LogisticRegression` accepts `alpha` directly. The training run evaluated 10, 1 and 0.1 and selected 10 for this classifier. Use the pinned environment to reproduce the search.

From this folder in PowerShell, with the existing project environment active, run the following command. When using the copy in the repository, you can replace `python` with `..\.venv\Scripts\python.exe`.

```powershell
python -B -m unittest -v
```

The examples return `[1 0]`. A 1 predicts survival and a 0 predicts death. The examples are synthetic and have no verified outcomes. Only load a trusted model file. The saved pipeline needs the accompanying Python module and compatible package versions.

## Daily work

| Day | [Week 1 · Explore](week1.ipynb) | [Week 2 · Prepare](week2.ipynb) | [Week 3 · Model](week3.ipynb) |
| --- | --- | --- | --- |
| 1 | NumPy arrays, types, broadcasting and checks | Drop columns above 40% missing, impute and compare null counts | Logistic regression, confusion matrix and classification report |
| 2 | Shape, head, tail, types and missing counts | Label encoding for the target and one-hot encoding for categories | Compare depths 2, 4 and 6 and draw the selected tree |
| 3 | Distributions, correlation heatmap and three observations | Standard and min–max scaling with examples | Forest feature importance and accuracy comparison |
| 4 | Histogram, box plot, scatter plot and pair plot | Correlation heatmap, target ranking and selected features | Five-fold grid search, results and model selection |
| 5 | Summary and cleaning decisions | Check X, y, row separation and class balance | Save the winning pipeline and verify predictions after reloading |

## Data and leakage checks

The seven prediction fields are `pclass`, `age`, `sibsp`, `parch`, `fare`, `sex` and `embarked`. Supply each field. Missing numeric values use training medians and missing text uses training modes. The encoder learns categories separately for sex and port. When a value is unfamiliar, it warns and replaces only that field’s indicators with their training proportions. For example, an unseen port gets the fitted shares of Q and S. This keeps the feature columns stable and avoids silently assigning the passenger to reference port C. These fractional values are a fallback. Accuracy on genuinely new categories is unknown.

There are 1,080 distinct profiles across those seven fields. A seeded grouped split keeps each profile together. Survival is 400/1,047 in training and 100/262 in testing. The same grouping rule applies to the five training folds. Different profiles may still belong to one family because ticket and family identifiers are unavailable.

## Week 1 CIA follow-up · 22 December 2026 (IST)

On 22 December 2026, two later CIA messages covered the five Week 1 topics. The first covered D1–D3 together and the second covered D4–D5 together. The day labels below identify the exercises revisited.

- **W1D1 · NumPy arrays.** Vectorized operations can run faster than Python loops. Contiguous arrays with a fixed numeric dtype can also use less memory than Python lists of numbers.
- **W1D2 · Inspecting the CSV.** Checking dtypes and null counts helps spot columns parsed as the wrong type and values that are missing.
- **W1D3 · Correlation and causation.** A third variable can influence both measures and create a correlation. An association alone cannot establish cause.
- **W1D4 · Comparing groups.** Box plots show the median, the interquartile range (IQR) and extreme observations, making groups easier to compare.
- **W1D5 · Reproducibility.** A reproducible README identifies the data source, environment, dependencies, transformations and random seeds, and explains how to run the work.

## Week 2 CIA follow-up · 22 December 2026 (IST)

These four insights were recorded as follow-ups on 22 December 2026. The labels refer to the [Week 2 exercises](week2.ipynb) revisited.

- **W2D1 · Missing values.** In skewed data, extreme values have less influence on the median than on the mean.
- **W2D2 · Categorical encoding.** One-hot encoding avoids imposing an artificial order on nominal categories.
- **W2D3 · Scaling.** Scaling helps prevent features with large numeric ranges from dominating distance calculations.
- **W2D4 · Feature selection.** Pearson correlation can miss nonlinear relationships and interactions between features. Outliers can also distort the result.

### Previously documented W2D5 insight

**W2D5 CIA insight.** Fitting a preprocessor on all rows would let test data influence the values learned during training. Fit it on training rows, then transform test rows without refitting. Here the grid search repeats that process inside each fold, including feature selection. The cleaned CSV is a record of the cleaning exercise and includes the target. Training starts from the raw CSV every time.

### Later discussion of Titanic preprocessing

On 22 December 2026, CIA gave general guidance on the Titanic approach. It recommended fitting correlation selection only on training rows, using a pipeline and handling unseen categories. Its row count lacked supporting evidence, so all counts here come from the local CSV. The response did not inspect or approve the source code. Whether the Full Stack Mentor reviewed the source before the original W2D5 lesson commit remains unverified.

### How the split was checked

The test suite traces the row indices used by the cleaner, scaler, categorical encoder and correlation selector in the actual grid search. Each step fits nine times on each of five training folds and once on all 1,047 training rows for the selected model. The selector also receives the matching training labels. No holdout rows enter these fits. Tests cover categories seen only in validation, new values after loading the saved pipeline, and missing required fields.

## What the models showed

| Classifier | Selected setting | Mean validation accuracy | Test accuracy | Correct out of 262 |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | alpha 10 | 79.86% | 77.10% | 202 |
| Decision tree | depth 4 | 78.70% | 80.53% | 211 |
| Random forest | depth 8, 100 trees | 80.90% | 79.39% | 208 |

Logistic regression cleared the 70% target. Predicting the majority class every time would have scored 61.83%. The depth-4 tree made three fewer errors than the forest on these test rows. The forest had the highest average accuracy across the five training folds, so it is the saved model. Using the test results to change that choice would make the test set part of model selection.

The unbounded forest is a useful warning. It classified about 97% of its training rows correctly but averaged only 77.6% on validation rows. Limiting depth to eight improved validation accuracy by about 3.3 percentage points. The small differences between the selected models leave room for their ranking to change on another sample.

[Tests](test_practice.py) check group separation, the missing-data cutoff and replacement values, the export, fitted state after transforming extreme inputs, grid selection, model reloads, invalid records and stored notebook outputs.

## Week 3 CIA follow-up · 22 December 2026 (IST)

On 22 December 2026, three later CIA messages covered the five Week 3 topics. The first covered D1, the second covered D2, and the third covered D3–D5 together. The day labels below identify the exercises revisited. The [Week 3 notebook](week3.ipynb) connects each takeaway to its corresponding results.

| Topic | Takeaway |
| --- | --- |
| D1 · Classification errors | Accuracy can hide which class the model struggles with. Read the confusion matrix alongside precision, recall, F1 and support for each class. |
| D2 · Tree depth | A shallow tree may miss real patterns. A deep tree may fit noise. Choose depth using validation scores. |
| D3 · Forest importance | Correlated predictors can share importance, which makes their individual rankings harder to interpret. |
| D4 · Grid search | Tune on training folds. Choosing settings using test scores can make the reported performance look too optimistic. |
| D5 · Saving the pipeline | Save the fitted preprocessing steps with the classifier so future records receive the same transformations. |
