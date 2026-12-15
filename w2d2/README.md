# Week 2 Day 2 — Feature scaling and selection

This exercise compares three scalers on 731 daily Capital Bikeshare records from 2011–2012. A high-demand day has at least 4,500 rentals. The workflow keeps the latest 183 days for testing and fits all preprocessing and feature selection on the earlier 548 days.

## Run it

From the repository root in PowerShell, using the internship's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w2d2\requirements.txt
.\.venv\Scripts\python.exe .\w2d2\scaling.py
.\.venv\Scripts\python.exe ".\w2d2\test scaling.py" -v
```

The executed [day 2 notebook](day%202.ipynb) shows the results and [scaling chart](scaling.png). Its first column uses the dataset's original normalized weather measurements. All columns show the same training days.

## What was encoded

| Encoder | Input | Trade-off |
| --- | --- | --- |
| LabelEncoder | Demand label, below threshold or high demand | Produces one integer per target label. The numbers identify the two classes. |
| OneHotEncoder | Season and workday status | Lets each category have its own indicator. It adds columns, and an unseen category produces zeros for that feature. |
| OrdinalEncoder | Weather severity | Preserves the order from clearer conditions to heavier precipitation. The spacing between codes is a modelling assumption. Unknown weather codes get `-1`. |

The source date sets the split. Total rentals define the label. Total, casual, and registered rental counts are excluded from the predictors, since they would reveal the answer. High-demand days made up 39.2% of the training period and 85.8% of the holdout. The class balance changes over time, and a shuffled split would hide that particular change.

## What scaling changed

I added one synthetic normalized wind reading of 1.5 in a separate stress test. The learned wind standard deviation rose by 23.08%, the min–max range rose by 204.62%, and the interquartile range moved by −0.16%. The original records and main comparison stay intact. StandardScaler uses the mean and standard deviation. MinMaxScaler uses the training endpoints. RobustScaler uses the median and interquartile range. It had the smallest change in learned spread in this example. [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html)

## Top five features

`SelectKBest(f_classif, k=5)` returned the same five training features for all three scalers. The F statistic divides between-group variation by within-group variation. A linear change of units scales both parts by the same factor.

| Feature | F score | Why it may matter |
| --- | ---: | --- |
| Temperature | 237.62 | Temperature can affect comfort on an outdoor trip. |
| Winter | 99.99 | Cold conditions and shorter daylight can influence winter trips. |
| Spring | 67.12 | Changing weather and more daylight can influence spring trips. |
| Weather severity | 40.08 | Mist and precipitation can discourage riding. |
| Summer | 32.07 | Warm weather and recreation can affect summer demand. |

These are individual associations on the training period. Season and temperature overlap, so the rankings do not establish separate effects or predictive performance.

## Self-review

- [x] Checked that every training date precedes the held-out dates.
- [x] Verified that changing held-out labels and values leaves the rankings unchanged.
- [x] Checked three scaler outputs, the top five features, and the synthetic outlier experiment.
- [x] Ran four tests and saved the notebook output and chart.

## Data source

Hadi Fanaee-T, *Bike Sharing* (2013), UCI Machine Learning Repository, DOI 10.24432/C5W894. The included `rides.csv` selects and renames eight columns from the published daily CSV. Values are unchanged. [UCI dataset](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
