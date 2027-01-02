# MedScan Diagnostics · Week 1

MedScan is an internship prototype that classifies pediatric chest radiographs as **Normal** or **Pneumonia**. Week 1 covers the research, model and evaluation design, and a runnable data pipeline skeleton. The prototype is for research and demonstration only.

| Week 1 requirement | Deliverable |
| --- | --- |
| Review three relevant sources | [Research review](docs/research-review.md) covers Kermany et al., ResNet and Grad-CAM. |
| Define the model and evaluation metrics | [Architecture and evaluation plan](docs/architecture-and-evaluation.md) defines the model, official splits, metrics, and acceptance criteria. |
| Set up the repository and data pipeline | [Data pipeline](data_pipeline.py) checks image integrity and exact duplicates, creates a local CSV manifest, and provides a reusable image-preparation function. |
| Analyze all project milestones | [Milestone roadmap](docs/milestone-roadmap.md) maps Weeks 1, 3, 6, 9 and 12 to deliverables and evidence. |

## Run the pipeline

From this folder, use Python 3.12 to create a virtual environment and install the dependency. These commands run in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Download and extract the [Kaggle Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) locally. The dataset root is the `chest_xray` folder that directly contains `train`, `val`, and `test`, each with `NORMAL` and `PNEUMONIA` subfolders.

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
.\.venv\Scripts\python.exe data_pipeline.py data/chest_xray --manifest artifacts/manifest.csv
```

The command prints actual per-split counts. `--manifest` is optional and expects a new filename. The manifest contains the relative path, source split, label, numeric class ID, and SHA-256 hash. The audit reports missing folders, invalid JPEG/PNG files, byte-identical images across splits, and byte-identical images with conflicting labels. The provided tests use generated images and can run without a Kaggle download.

The [architecture diagram](docs/architecture.html) shows how the Week 1 skeleton connects to training, held-out evaluation, and the planned FastAPI and Gradio demo. Real-dataset audit, training, and test metrics are scheduled for later milestones.

![Week 1 validates and prepares chest X-rays. The planned ResNet-18 model feeds held-out evaluation and the FastAPI and Gradio demo.](docs/architecture.svg)
