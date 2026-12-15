# Architecture and evaluation

## Dataset and split policy

Use the Kaggle Chest X-Ray Images (Pneumonia) release. Its two directory labels are `NORMAL` (0) and `PNEUMONIA` (1). Pneumonia is the specific abnormality represented in this binary project. Keep the official train, validation, and test partitions. Published reference counts are shown below. The local audit will report counts for the actual download. [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), [published split counts](https://pmc.ncbi.nlm.nih.gov/articles/PMC8506182/)

| Official split | Normal | Pneumonia | Use |
| --- | ---: | ---: | --- |
| `train` | 1,341 | 3,875 | Fit models and compare settings using internal folds. |
| `val` | 8 | 8 | Sanity-check the locked candidate. Any metric from 16 images carries substantial uncertainty. |
| `test` | 234 | 390 | Evaluate the final frozen model and threshold. |

Generate the local manifest with the Week 1 pipeline. Before training, check for near-duplicates and repeat patients where reliable identifiers are available. Group internal folds by patient if identifiers support it. If they are unavailable, record that the validation is image-level and that exact hashes cannot rule out repeat patients or re-encoded copies. Resolve any verified split overlap before claiming held-out performance. Keep dataset files and manifests local.

## Model and inference

1. Apply EXIF orientation, convert to grayscale, replicate to three channels, and resize with centered zero-padding to preserve aspect ratio at 224 × 224 pixels. Inspect the padding and markers as possible shortcuts during error analysis.
2. Convert to a floating-point `3 × 224 × 224` tensor in `[0, 1]` and normalize with the ImageNet channel means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`. The Week 1 helper implements image preparation. Tensor conversion and normalization belong to the Week 3 loader. The aspect-preserving step is specific to MedScan. [Torchvision weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
3. Pass the tensor through an ImageNet-initialized ResNet-18. Global average pooling gives a 512-feature vector. Replace the original head with `Linear(512, 2)` and train with cross-entropy on logits. Use training-fold counts if applying class weights. Treat softmax of the second logit relative to both logits as the pneumonia score.
4. Start with a frozen backbone and train the head. Compare against unfreezing the last residual stage in Week 6 using the same internal folds. Log split membership, seed, learning rates, class weights, weights version, training curves, and evaluation results in MLflow. Use the same deterministic image preparation for evaluation and serving. Any augmentation is restricted to training folds.
5. Package the selected checkpoint, class mapping, preprocessing version, and threshold together. FastAPI will accept a validated JPEG or PNG and return the predicted label, scores, model version, and a requested Grad-CAM overlay. The local Gradio demo will use the same inference path. Grad-CAM will use gradients at the last residual block, with one overlay per requested class.

## Evaluation protocol

Compare configurations on seeded, stratified internal folds of `train`, using patient groups where possible. Rank by mean ROC-AUC. Document a baseline at threshold 0.50 and select the final threshold by maximizing pneumonia F1 on pooled out-of-fold predictions, favoring higher sensitivity on ties. Refit the winning configuration on the official training set, freeze the threshold, and keep the official test results out of configuration selection. Report the sample counts and a 95% bootstrap interval for test ROC-AUC, using patient-level resampling when reliable IDs support it and otherwise labeling the interval image-level.

| Measure | Definition and use |
| --- | --- |
| ROC-AUC | Threshold-independent ranking metric on pneumonia scores. The brief sets a held-out test target of **≥ 0.87**. |
| Pneumonia F1 and macro-F1 | Pneumonia F1 is the harmonic mean of precision and recall for the positive class. Macro-F1 averages the two class F1 scores equally. Use the frozen threshold. |
| Confusion matrix and class support | Report TP, TN, FP and FN with Pneumonia as positive and include counts for both classes. |
| Sensitivity, specificity and pneumonia FNR | Record `TP/(TP+FN)`, `TN/(TN+FP)` and `FN/(FN+TP)` at the frozen threshold. Report missing denominators as undefined. |

The project brief permits a binary task. Its acceptance checklist also asks for heatmaps for three classes and a COVID-19 false-negative rate below 15%. The selected release has only two class labels and lacks a COVID-19 reference label. The binary design plans heatmaps for both supported classes and reports pneumonia FNR. COVID-19 FNR is unavailable. Confirm the binary interpretation with the mentor before treating those two checklist items as accepted. A three-class requirement would need an approved dataset with a documented COVID-19 ground truth and suitable supplied splits.

Treat the results as a pediatric, single-source research evaluation. In the model card, describe data provenance, external validation gaps, available subgroup evidence, split limitations, and failure examples. Keep the demonstration out of clinical decision-making.
