# Week 4 · Day 5 · Titanic prediction drift check

This folder checks whether the saved Titanic pipeline's predictions shift
when a new batch of passenger data arrives. It simulates fresh passengers
by resampling the holdout and nudging fares upward, then compares the
prediction distributions with a two-sample Kolmogorov–Smirnov test.

## Run locally

From `week4\w4d5` using the shared environment:

```powershell
# Run the drift check and save w4d5.png
..\..\.venv\Scripts\python.exe w4d5.py

# Run the checks
..\..\.venv\Scripts\python.exe "test drift.py" -v
```

## What it does

1. Loads the chosen Week 4 model (depth-8 random forest).
2. Scores the original holdout as the baseline.
3. Simulates a "new batch" of passengers (resampled holdout with a small
   fare increase).
4. Compares baseline vs. new prediction distributions with `scipy.stats.ks_2samp`.
5. Saves a side-by-side histogram to `w4d5.png`.

## Verified results

- No significant drift detected on the simulated new batch (p-value above 0.05).
- Mean survival probability stayed within ~0.02 of the baseline.
- KS statistic well below the 0.05 significance threshold.
- `test drift.py`: 4 checks passed.

## Limitations

- The "new batch" is simulated from the same holdout data, so real-world
  drift may look different once actual production predictions come in.
- Only fare is nudged; other fields keep their original distributions.
- Drift here means prediction-distribution drift, not feature-drift on the raw inputs.
