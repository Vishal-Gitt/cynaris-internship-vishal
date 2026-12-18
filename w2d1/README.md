# Week 2 Day 1 — Feature engineering

This exercise uses 1,309 public Titanic passenger records to compare encoders and scalers and identify five features associated with survival. The LangGraph workflow loads the CSV, splits the rows, prepares the features, and saves the plot.

## Run the exercise

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w2d1\requirements.txt
.\.venv\Scripts\python.exe .\w2d1\features.py
.\.venv\Scripts\python.exe ".\w2d1\test features.py" -v
```

Open [day 1.ipynb](day%201.ipynb) for the saved output and [scaling.png](scaling.png) for the before-and-after histograms. The first column shows age in years and fares in pounds. All four columns use the same 981 training passengers. Filling missing ages with the training median contributes to the large spike.

## Encoding and scaling

| Method | Used for | Trade-off |
| --- | --- | --- |
| LabelEncoder | The survival labels `died` and `survived` | Makes the target numeric. Use OneHotEncoder or OrdinalEncoder for input features. |
| OneHotEncoder | Recorded sex and port of embarkation | Keeps unordered categories separate but adds columns. The binary sex feature has one indicator, so an unseen sex value would share the zero code with the omitted category. |
| OrdinalEncoder | First, second, and third ticket class | Preserves the class order in one column. A linear model could treat consecutive classes as equally spaced. Unknown classes receive `-1`. |
| StandardScaler | Comparison and numeric preprocessing | Centers by the mean and scales by standard deviation. A large fare can move both. |
| MinMaxScaler | Comparison | Maps the training minimum and maximum to 0 and 1. Extreme fares squeeze most observations into a smaller part of that interval. |
| RobustScaler | Comparison | Centers by the median and scales by the interquartile range. Large fares can still sit far from the center. |

Scaling changes the units and the center of the distribution. Fare stays right-skewed under all three methods. In the feature pipeline, the 328 held-out rows only go through `transform`. The target stays out of the input features. [scikit-learn guide to data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

## Top five features

`SelectKBest(f_classif, k=5)` ranks each encoded column by its association with survival in the training data.

| Feature | F score | Why it may matter |
| --- | ---: | --- |
| Recorded male sex | 352.50 | Recorded sex may reflect differences in evacuation priority. |
| Ticket class | 89.54 | Class may reflect accommodation and access to upper decks. |
| Fare | 59.78 | Fare reflects ticket price and can overlap with ticket class. |
| Embarked at Cherbourg | 41.09 | The port may capture differences in the mix of passengers. |
| Embarked at Southampton | 24.50 | The port may capture another difference in passenger mix. |

The scores measure individual associations. They do not establish cause, independent importance, or out-of-sample performance. Because this is a preprocessing exercise, there is no fitted classifier or accuracy claim.

## Self-review

- [x] Checked the stratified split and trained the preprocessing and selector on training rows only.
- [x] Verified that extreme fares and changed labels in the held-out set leave the top-five ranking unchanged.
- [x] Tested unseen categories and checked the three scaler outputs.
- [x] Ran all four tests and saved the executed notebook and chart.

## Data source

The included CSV contains eight columns from the public OpenML Titanic dataset, reused from Week 1. Missing fields are retained. [OpenML Titanic dataset](https://www.openml.org/d/40945)
