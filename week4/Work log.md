# Week 4 work log · pending

Cynaris blocks future dates. These entries have not been submitted. Hours were supplied by Vishal.

## 25 Dec 2026 · Day 1 · 2 hours

I compared three Titanic models using ROC curves. The random forest led on validation AUC, while the tree scored highest on the holdout.

Python, scikit-learn, Matplotlib

## 26 Dec 2026 · Day 2 · 2.5 hours

I compared the grid and random searches and wrote the evaluation report. Limiting forest depth to eight improved validation accuracy.

Python, pandas, scikit-learn

## 27 Dec 2026 · Day 3 · 3 hours

I cleaned up the three earlier notebooks and reran them from scratch. Both joblib and pickle kept the same predictions on all 262 holdout rows.

Jupyter, scikit-learn, joblib, pickle

## 28 Dec 2026 · Day 4 · 3 hours

I served the saved Titanic pipeline with FastAPI, added Pydantic validation, batch scoring and readiness checks, and ran a live uvicorn smoke check.

Python, FastAPI, Pydantic, uvicorn

## 29 Dec 2026 · Day 5 · 2 hours

I checked whether predictions drift on a simulated new batch of passengers using a KS test. No significant drift was detected, and the check script passed all 4 tests.

Python, scipy, scikit-learn, Matplotlib

## 30 Dec 2026 · Day 6 · 2.5 hours

I verified deployment readiness — model artifact, FastAPI import, pinned requirements — and added a Dockerfile and docker-compose.yml for containerized local deployment. All 4 readiness checks passed.

Python, Docker, GitHub Actions

