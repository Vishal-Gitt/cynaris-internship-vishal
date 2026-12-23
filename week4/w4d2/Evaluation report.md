# Titanic survival evaluation

## Project overview

Which of three classifiers best ranks passengers by their chance of survival? I used the mean ROC-AUC across five grouped training folds to choose a model. The holdout shows how that choice performed on a separate set of passengers.

## Dataset

The existing Titanic extract has 1,309 rows. The grouped split placed 1,047 rows in training and 262 in the holdout. Of the holdout passengers, 100 survived. Identical combinations of the seven input fields stay in the same split. The pipeline fits imputation, encoding, scaling and feature selection within each training fold.

## Models trained

The Week 3 accuracy search chose logistic regression with alpha 10, a depth-4 decision tree and a depth-8 random forest with 100 trees. Their mean training-fold validation AUCs were 0.8348, 0.8363 and 0.8472 respectively. The [ROC and learning curves](../w4d1/w4d1.png) show the holdout ranking and how the forest responded to more data.

## Holdout results

Survival is the positive class. Accuracy, precision, recall and F1 use the predicted labels. ROC-AUC uses the survival probabilities.

| Model | Accuracy | Precision | Recall | F1 | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7710 | 0.7326 | 0.6300 | 0.6774 | 0.8463 |
| Decision tree | 0.8053 | 0.7634 | 0.7100 | 0.7358 | 0.8573 |
| Random forest | 0.7939 | 0.7949 | 0.6200 | 0.6966 | 0.8505 |

## Recommendation

I would keep the **depth-8 random forest** for ranking. It led on mean validation AUC and had the highest holdout precision. The decision tree led on holdout AUC, accuracy, recall and F1. It identified 71 survivors to the forest’s 62, with 22 false positives to the forest’s 16. If missing a survivor were the main concern, I would compare thresholds on training folds before choosing an operating point.

Limiting tree depth helped the forest generalize. Without a depth limit, mean training accuracy was 96.92% and validation accuracy was 77.56%. At depth eight, these were 89.52% and 80.90%. The [depth comparison](w4d2.png) also shows the shallow decision tree losing accuracy on both sets at depth two.

## Limitations and next steps

The same folds informed hyperparameter selection and the AUC ranking, so the validation scores can be optimistic. The holdout was examined in Week 3, and small differences here may change with another sample. Identical profiles are kept together, but family identifiers are unavailable. I would use nested grouped validation and a fresh evaluation sample before drawing stronger conclusions.
