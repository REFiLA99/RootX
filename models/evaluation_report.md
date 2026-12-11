# ROOTX – Crop Recommendation Model Evaluation Report

## 1. Dataset & Data Quality Summary
- **Dataset Path:** `data\crop_recommendation.csv`
- **Initial Rows:** 2200
- **Duplicate Rows Removed:** 0
- **Final Clean Rows:** 2200
- **Target Classes (Crops):** 22
- **Split Strategy:** 80:20 Stratified Train-Test Split (random_state=42) (1760 train / 440 test)
- **Cross-Validation Strategy:** 5-Fold Stratified Cross-Validation on Training Set

## 2. Classifier Comparison (Held-Out 20% Test Set & 5-Fold CV)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest **(Selected)** | 0.9932 | 0.9935 | 0.9932 | 0.9932 | 0.9960 ± 0.0039 | 0.9960 ± 0.0039 |
| Decision Tree | 0.9795 | 0.9806 | 0.9795 | 0.9794 | 0.9852 ± 0.0068 | 0.9852 ± 0.0068 |
| Support Vector Machine | 0.9886 | 0.9896 | 0.9886 | 0.9887 | 0.9824 ± 0.0049 | 0.9822 ± 0.0049 |
| K-Nearest Neighbors | 0.9818 | 0.9829 | 0.9818 | 0.9816 | 0.9682 ± 0.0117 | 0.9680 ± 0.0121 |

## 3. Selected Production Model: `Random Forest`
- Selected automatically by highest held-out Macro F1-score (`0.9932`) and 5-fold CV Macro F1-score (`0.9960`).
- Preprocessing (`StandardScaler` and `LabelEncoder`) was fitted strictly on the 80% training split inside scikit-learn `Pipeline` objects to prevent data leakage.

## 4. Random Forest Feature Importances (Global)

| Feature | Importance |
|---|---:|
| `rainfall` | 0.2227 |
| `humidity` | 0.2160 |
| `K` | 0.1747 |
| `P` | 0.1491 |
| `N` | 0.1048 |
| `temperature` | 0.0775 |
| `ph` | 0.0552 |

> **Note on Feature Importance:** Feature importances measure predictive contribution within the trained Random Forest splits on this dataset and do not prove agronomic causation.