# Week 1 Day 5 — Data visualisation

This exercise uses LangGraph to run a local Matplotlib and Seaborn workflow on 32 years of India electricity-access data. It reads the cleaned World Bank data from [Day 3](../w1d3/README.md). The source and licence are documented in the [Day 2 notes](../w1d2/README.md).

## Run it

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\w1d5\requirements.txt
.\.venv\Scripts\python.exe .\w1d5\plots.py
.\.venv\Scripts\python.exe ".\w1d5\test plots.py" -v
```

The executed notebook [day 5.ipynb](day%205.ipynb) contains the run output and the three charts. Open [chart guide.html](chart%20guide.html) in a browser to see the Blueprint diagram explaining when to use each chart.

## What the charts show

- **Trend.** The line chart shows rural access rising from 39.6% to 99.9%. The gap between urban and rural access fell from 43.2 to 0.1 percentage points.
- **Spread.** The box plots show the middle half and spread of the annual values across all 32 years in each group. The rural values span a wider range than the urban values.
- **Correlation.** The Seaborn heatmap compares the three series over the same 32 years. Shared growth can raise correlations in levels. The printed summary also compares changes between consecutive years.

## Self-review

- [x] Checked 96 input rows and 32 complete years across three population groups.
- [x] Verified the line chart, box plots, and annotated correlation heatmap.
- [x] Ran four tests covering valid data, duplicates, out-of-range values, and the complete workflow.
- [x] Saved an executed notebook with the real output and charts.
- [x] Completed two CIA reviews before committing. The feedback prompted the gap annotation and the year-to-year comparison.
