# Breast Cancer Classification – Baseline vs Tuned Models

Predicting whether a breast tumour is **malignant** or **benign** from 30 cell-nucleus measurements, comparing five
classic machine-learning models before and after hyperparameter tuning.

**Best result:** tuned Logistic Regression – **98.2% test accuracy** (112 of 114 test tumours correct,
0 false alarms, 2 missed cancers).

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
UCI Machine Learning Repository.

- 569 tumour samples, 30 numeric features, target `diagnosis` (M = malignant, B = benign)
- 357 benign (62.7%), 212 malignant (37.3%)
- Features describe cell nuclei from a digitised image of a fine-needle aspirate: radius, texture, perimeter,
  area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension, each as mean,
  standard error and "worst" (largest) value

## Method

1. **Cleaning:** dropped an empty column (`Unnamed: 32`, caused by a trailing comma in the CSV header) and the
   `id` column; encoded M = 1, B = 0. No missing values or duplicates.
2. **Exploration:** class balance, feature correlation with the diagnosis, size-feature multicollinearity.
3. **Split:** 80% train / 20% test, stratified, `random_state=42`. `StandardScaler` inside a `Pipeline` to avoid
   data leakage.
4. **Baseline models** with default settings: Logistic Regression, Decision Tree, Random Forest, SVM, KNN.
5. **Tuning:** `GridSearchCV` with 5-fold stratified cross-validation, optimising accuracy.
6. **Comparison:** accuracy, cross-validated accuracy, precision, recall, F1, overfitting gap and missed cancers.

## Results

| Model | Baseline test acc. | Tuned test acc. | Tuned CV acc. | Missed cancers (baseline → tuned) |
|---|---|---|---|---|
| Logistic Regression | 96.5% | **98.2%** | 97.4% | 3 → 2 |
| SVM | 97.4% | 97.4% | 97.6% | 3 → 3 |
| Random Forest | 97.4% | 97.4% | 96.7% | 3 → 3 |
| KNN | 95.6% | 96.5% | 97.6% | 4 → 4 |
| Decision Tree | 93.0% | 93.0% | 94.1% | 4 → 8 |

Reference: always predicting "benign" gives 63.2% accuracy.

**Key findings**

- The strongest predictors are tumour size and shape irregularity (`concave_points_worst`, r = 0.79 with the
  diagnosis).
- Regularised Logistic Regression (C = 0.1) generalises best on this small, nearly linearly separable dataset.
- Tuning the Decision Tree for accuracy kept accuracy at 93.0% but doubled missed cancers (4 → 8). For medical
  diagnosis, recall on the malignant class matters more than accuracy alone.

## How to run

```bash
git clone https://github.com/<your-username>/breast-cancer-classification.git
cd breast-cancer-classification
pip install -r requirements.txt
jupyter notebook breast_cancer_models.ipynb
```

## Repository structure

```
├── breast_cancer_models.ipynb   # full analysis with outputs
├── data/data.csv                # dataset (CC BY 4.0)
├── requirements.txt
└── README.md
```

## Possible next steps

- Tune for recall or F1 instead of accuracy, or use `class_weight="balanced"`
- Feature selection or PCA to handle correlated size features
- Gradient boosting (e.g. XGBoost) and repeated cross-validation

## Data source and license

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This project is for learning purposes only and is not a medical diagnostic tool.
