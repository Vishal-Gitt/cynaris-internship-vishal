# Week 1 Day 4 — Exploratory data analysis

The analysis uses Pandas to inspect 1,309 Titanic passenger records, Matplotlib to chart the results, and LangGraph to run loading, inspection, and plotting in order.

## Run it

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w1d4\requirements.txt
.\.venv\Scripts\python.exe .\w1d4\eda.py
```

Open `day 4.ipynb` for the executed output and all three plots. In a notebook environment, run the cell from the `w1d4` folder with the listed dependencies installed.

Open [the workflow diagram](eda%20flow.html) in a browser for a visual overview.

## Five observations

1. Third class accounts for 709 of 1,309 passenger records.
2. Survival was 61.9% in first class and 25.5% in third class.
3. Age is missing for 263 passengers and cabin for 1,014.
4. Fare has a median of 14.45, a mean of 33.30, and a maximum of 512.33.
5. New York, NY is the most frequent reported home or destination, with 64 records.

## EDA narrative

The Titanic passenger records are dominated by third class, which accounts for 709 of the 1,309 passengers in this extract. Survival varies across the recorded classes: 61.9 percent in first class and 25.5 percent in third class. This is an association. Differences in passenger demographics and access to evacuation could contribute, and the table alone cannot establish a cause.

Fare is strongly right skewed. Its median is 14.45, its mean is 33.30, and the maximum reaches 512.33. The seventeen zero fares deserve checking against ticket records before deciding whether they represent valid fares or placeholders. Higher class codes, such as third class, tend to have lower fares (Pearson r = -0.56). Because class is ordinal, fare distributions are worth comparing within each class.

Age is missing for 263 passengers and cabin for 1,014. Home or destination is missing for 564 passengers (43.1 percent). New York leads among the reported locations, but some labels combine an origin and a destination. The missing entries limit what the ranking represents. Before further analysis, I would standardize place labels, check whether missingness varies by class, and document any data changes. I would also check whether shared family tickets explain unusually high recorded passenger fares.

## CIA review

Two CIA interactions covered missing values, the correlation heatmap, and the top-ten chart. The charts use observed values and show their sample sizes. The location chart reports the missing share, and the narrative explains how to interpret the class–fare correlation.

## Self-review

- [x] Ran and inspected the column information, descriptive statistics, and missing-value counts.
- [x] Verified six numeric distributions, a Pearson correlation heatmap, and a top-ten category chart.
- [x] Checked the five observations and 200-word narrative against the data.
- [x] Saved the executed notebook and verified all three images render.

## Data source

OpenML Titanic dataset 40945, based on the Titanic passenger data assembled by Thomas Cason and others. OpenML labels the dataset as Public. The included CSV contains ten selected columns converted from the published Parquet file. Passenger names and ticket numbers were omitted, and missing values were retained. [OpenML dataset](https://www.openml.org/d/40945) · [OpenML metadata](https://www.openml.org/api/v1/json/data/40945)
