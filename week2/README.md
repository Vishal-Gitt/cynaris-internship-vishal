# MedScan Diagnostics · Week 2

Week 2 converts the Week 1 architecture into a scoped implementation plan, risk register, draft model card and mentor confirmation notes before any model training begins.

**Status:** Design and risk docs complete. **Paused on one human decision** before real-dataset training: confirm whether the binary Kaggle dataset (Normal vs. Pneumonia) is accepted, or whether a verified three-class dataset with COVID-19 labels is required.

| Deliverable | Purpose |
| --- | --- |
| [Approach and risks](approach%20and%20risks.md) | Reconciles all five acceptance criteria with chosen tools, risks and mitigations. |
| [Draft model card](model%20card.md) | Records dataset provenance, intended use, bias limits and unmeasured metric slots. |
| [Flow plan](flow%20plan.html) | Shows the Week 2–4 gate from mentor scope decision to baseline, API and demo. |
| [Review notes](review%20notes.md) | Ready-to-send confirmation notes for the project mentor. |

## What happens next

- Once the mentor confirms the label scope and ROC-AUC definition, download the approved dataset locally into `week1/data/` (kept out of Git).
- Move directly into [Week 3](../week3/README.md) to run the manifest audit, fold isolation checks and baseline training.
- Keep all real-dataset metrics marked pending until measured on the actual download.
