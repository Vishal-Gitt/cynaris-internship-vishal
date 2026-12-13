# Week 1 Day 3 — Data Loading, Cleaning & Inspection

This workflow uses Pandas to load, inspect, and clean the India electricity-access CSV from Day 2. LangGraph runs the three local steps in order: load and inspect, clean, then export.

## Run it

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w1d3\requirements.txt
.\.venv\Scripts\python.exe ".\w1d3\clean data.py"
.\.venv\Scripts\python.exe ".\w1d3\test data.py" -v
```

The script defaults to `w1d2/india-electricity-access.csv` and writes `w1d3/clean data.csv`. You can pass `--input` and `--output` to use other file paths. The executed notebook `day 3.ipynb` shows the preview, data types, missing-value counts, and summary produced by the script.

## Cleaning decisions

- Load values as text so that invalid numbers can be counted during cleaning.
- Trim and uppercase country and indicator codes. Keep three-letter country codes, nonempty indicator codes, whole years from 1900 to 2100, and percentages from 0 to 100.
- Drop exact duplicate observations. Report conflicting values for the same country, indicator, and year as an error.
- Keep the original reported values. Missing percentages are dropped because this exercise is about inspecting and cleaning reported observations.

## Results and self-review

- [x] Verified the World Bank input has 198 rows and 4 columns.
- [x] Verified that removing 102 incomplete observations leaves 96 rows from 1993 to 2024.
- [x] Checked the exported CSV for missing values, duplicate keys, and percentages outside 0–100.
- [x] Ran six unit and workflow tests, including missing columns, malformed values, and duplicates.
- [x] Recorded output in the executed notebook.

Data source: World Bank, World Development Indicators, SDG 7.1.1 Electrification Dataset. The original source links and CC BY 4.0 attribution are in the [Day 2 README](../w1d2/README.md).
