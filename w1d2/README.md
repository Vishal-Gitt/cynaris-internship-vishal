# Week 1 Day 2 — Pandas

The exercise uses World Bank electricity access data for India. The source CSV contains national, rural, and urban percentages by year, including blanks for years without a published value.

## Run the exercise

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w1d2\requirements.txt
.\.venv\Scripts\python.exe .\w1d2\pandas-analysis.py
```

The script prints the input shape, column types, and first ten rows. It keeps valid observations from 2000 onward, joins readable population labels to their indicator codes, and shows summary statistics and a year-by-group pivot. Group means give equal weight to each available annual observation.

The script exports the same cleaned table as CSV and Snappy-compressed Parquet, then compares their sizes in bytes. The size comparison applies to this dataset and these settings. `pandas-output.ipynb` contains the output of an executed notebook cell.

## Data source

World Bank World Development Indicators, SDG 7.1.1 Electrification Dataset, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Downloaded on 11 December 2026. The original CSV downloads were filtered to India (`IND`) and reshaped to one row per year and indicator. Source percentages were copied as published.

- [National electricity access](https://data.worldbank.org/indicator/EG.ELC.ACCS.ZS?locations=IN)
- [Rural electricity access](https://data.worldbank.org/indicator/EG.ELC.ACCS.RU.ZS?locations=IN)
- [Urban electricity access](https://data.worldbank.org/indicator/EG.ELC.ACCS.UR.ZS?locations=IN)

## Self-review

- [x] Loaded the real India CSV and printed its shape, column types, and first ten rows.
- [x] Documented and ran filtering, grouping, merging, and pivoting.
- [x] Checked the cleaned data for missing group labels and duplicate year/group pairs.
- [x] Reopened the CSV and Parquet exports and verified that both contain the same cleaned values.
- [x] Compared the file sizes and saved the executed notebook output.
