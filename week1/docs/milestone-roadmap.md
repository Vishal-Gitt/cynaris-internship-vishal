# Milestone roadmap

| Week | Milestone | Deliverables and evidence |
| --- | --- | --- |
| **1** | Research + architecture design | Three reviewed sources, a documented ResNet-18 and evaluation protocol, a GitHub README, and a split-aware pipeline skeleton with synthetic checks. |
| **3** | Data pipeline + baseline model | Audit the downloaded release and record observed split counts. Build the model-ready loader, train the frozen-backbone baseline, and write the benchmark report with validation results and a confusion matrix. |
| **6** | Core model + experimentation | Compare at least two hyperparameter configurations on the same internal folds. Record parameters, metrics, and artifacts in MLflow. Lock the winning configuration and threshold. Document the held-out ROC-AUC, F1 and error analysis. |
| **9** | Integration + testing | Serve the model through FastAPI. Write integration tests for valid and invalid inputs and expected responses. Run a 50-concurrent-request load test against the local serving environment and document latency, throughput, and errors. |
| **12** | Final demo + model card | Run the local Gradio demo and record a five-minute end-to-end walkthrough. Submit the model card with dataset provenance, metrics, limitations, bias audit, and deployment guide. Push the final code with passing CI. |

The [architecture and evaluation plan](architecture-and-evaluation.md) records the test AUC target and the open acceptance question about the COVID-specific requirements. [Cynaris client project](https://cynarissolutions.com/candidate/client-project)
