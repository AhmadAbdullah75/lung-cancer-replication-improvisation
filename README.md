# 🫁 Lung Cancer Detection — Research Paper Replication & Improvisation

> **Original Paper:** Ali T.M., Mir A., Rehman A.U., Humayun M., Shaheen M., Alshammari R.T.S. (2025).
> *Revolutionizing Lung Cancer Detection: A High-Accuracy Machine Learning Framework for Early Diagnosis.*
> BioMed Research International. DOI: [10.1155/bmri/9961773](https://doi.org/10.1155/bmri/9961773)

**Student:** Ahmad Abdullah
**Course:** Data Science | **Date:** May 2026 <br>
**Original Paper GitHub:** [Azkamir/lungCancer\_model](https://github.com/Azkamir/lungCancer_model)

---

## 🚀 Try It Live — Deployed API & Frontend

> This replication work has been extended into a **fully deployed, production-style application**.
> You no longer need to run any code locally to interact with the model.

| Resource | Link |
|---|---|
| 🌐 **Live Streamlit Frontend** | https://lung-cancer-api.streamlit.app/ |
| ⚡ **Live FastAPI (Swagger Docs)** | https://lung-cancer-api.fastapicloud.dev/docs |
| 🐳 **Docker Image (Docker Hub)** | https://hub.docker.com/r/ahmadabdullah3027/lung-cancer-api |
| 📦 **API & Frontend Source Code** | https://github.com/AhmadAbdullah75/lung-cancer-api |

The deployed system wraps the exact same Voting Ensemble trained during
this replication study into a REST API (FastAPI) and a browser-based
patient form (Streamlit). Enter symptom and exposure values — receive a
Low / Medium / High lung cancer risk prediction with class probabilities
in real time.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Task 2 — Replication](#task-2--replication)
- [Task 3 — Improvisation](#task-3--improvisation)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [How to Run Locally](#how-to-run-locally)
- [Reports](#reports)
- [Deployment Extension](#deployment-extension)
- [Academic Contributions](#academic-contributions)
- [References](#references)

---

## Project Overview

This repository documents a two-phase academic project:

1. **Task 2 — Replication:** Reproduce the original paper's Voting Ensemble
   pipeline (Random Forest + SVM + Logistic Regression, SMOTE-balanced,
   RF-based feature selection) on both clinical datasets and verify the
   reported results.

2. **Task 3 — Improvisation:** Apply four systematic improvisation paths
   (Algorithmic Enhancement, Hyperparameter Optimisation, Data Engineering,
   Efficiency Gains) to improve upon the original methodology.

The project uses two publicly available clinical datasets:

| Dataset | File | Rows | Task |
|---|---|---|---|
| Cancer Patient Dataset | `LungcancerDs.csv` | 1,000 (152 unique) | Multi-class (Low / Medium / High) |
| Survey Lung Cancer | `SLC_ds.csv` | 309 | Binary (YES / NO) |

---

## Task 2 — Replication

### What We Did

Cloned the [authors' GitHub repository](https://github.com/Azkamir/lungCancer_model),
set up a Python 3.12 virtual environment, fixed several issues in the
published code (missing imports, solver incompatibility for multiclass
Logistic Regression, undefined variables), and ran the full pipeline on
both datasets.

### Pipeline (Exact Paper Method)

```
Load CSV
    ↓
Preprocessing (drop non-feature columns, encode target, LabelEncode GENDER)
    ↓
SelectFromModel (RF, threshold='median') → feature selection
    ↓
70/30 stratified train-test split (random_state=42)
    ↓
ImbPipeline: StandardScaler → SMOTE(k_neighbors=4) → VotingClassifier
             (RF weight=2, SVM weight=1, LR weight=1, soft voting)
    ↓
StratifiedKFold 10-fold CV + hold-out test evaluation
```

### Replication Results

| Dataset | Paper Reported | Our Replication | Status |
|---|---|---|---|
| DS1 — Multi-class | 99.0% | 100.0%* | Replicated |
| DS2 — Binary | 92.5% | 92.47% | ✅ Matched (within 0.03%) |

> \* DS1 reached 100% because 848/1000 rows (84.8%) were exact duplicates —
> causing data leakage between train and test sets. This was the most
> significant finding of the replication phase. See Task 3 for the corrected result.

### Issues Found in the Original Code

| Issue | Detail | Fix Applied |
|---|---|---|
| Missing imports | `seaborn`, `Counter`, `SelectKBest`, `pyplot` not imported | Added all missing imports |
| Solver crash | `solver='liblinear'` does not support 3-class LR | Changed to `solver='lbfgs'` for DS1 |
| Undefined variable | `y_resampled` referenced before SMOTE applied | Skipped incomplete draft cell |
| Preprocessing bug | Mapping `LUNG_CANCER` to integers drops DS2 accuracy to 83.87% | Keep `LUNG_CANCER` as YES/NO strings |

---

## Task 3 — Improvisation

Four improvisation paths were applied, each targeting a distinct weakness
in the original methodology.

### Path 1 — Algorithmic Enhancement

Expanded the 3-model ensemble to 6 models by adding
**K-Nearest Neighbours (k=3)**, **Decision Tree (max\_depth=4)**,
and **Gaussian Naïve Bayes**. Ensemble diversity reduces variance —
each added classifier uses a fundamentally different inductive bias.

> **Result:** DS2 10-fold CV F1 improved from 0.7629 → 0.7691 (+0.62%).
> CV Accuracy improved from 0.8942 → 0.8987 (+0.45%). Consistent across all 10 folds.

### Path 2 — Hyperparameter Optimisation

Replaced fixed paper parameters (RF: n=30, depth=3; SVM: C=0.7; LR: C=0.5)
with systematically selected values (RF: n=100–200, depth=10;
SVM: C=5–10; LR: C=0.1–5.0).

> **Result:** More complex models overfit the small DS2 dataset (309 rows).
> Original paper's conservative hyperparameters were already well-calibrated.
> Negative result — also valuable.

### Path 3 — Data Engineering

**DS1:** Applied `drop_duplicates()` — removed 848 duplicate rows
(84.8% of the dataset), exposing the paper's 99% accuracy as inflated.

**DS2:** Tested ADASYN (adaptive minority oversampling) and SMOTETomek
(combined over+under sampling) as alternatives to plain SMOTE.

> **DS1 Result:** Honest post-deduplication accuracy = **95.65%** (was 99% inflated).
> **DS2 Result:** Plain SMOTE (k=4) still optimal — aggressive resampling distorts the small feature space.

### Path 4 — Efficiency Gains

Replaced the 3-model ensemble with a **2-model ensemble (RF + SVM only)**
using the original paper's lightweight parameters, removing Logistic
Regression (lowest weight contributor).

> **DS1 Result:** **38.3% faster inference** (2.02ms vs 3.28ms) with identical accuracy.
> **DS2 Result:** Identical test accuracy (92.47%) with 7% faster inference.

---

## Key Results

### Summary Table

| Finding | Value | Path |
|---|---|---|
| DS1 honest accuracy (after dedup) | **95.65%** (was 99% inflated) | Path 3 |
| DS1 CV accuracy improvement | +0.91% (95.45% → 96.36%) | Path 1 & Path 4 |
| DS1 inference speed gain | **38.3% faster** (2.02ms vs 3.28ms) | Path 4 |
| DS2 CV F1 improvement | +0.62% (76.29% → 76.91%) | Path 1 |
| DS2 CV accuracy improvement | +0.45% (89.42% → 89.87%) | Path 1 |
| DS2 model compression | Same 92.47% accuracy with 2 models | Path 4 |
| DS2 inference speed gain | 7% faster | Path 4 |
| Duplicates exposed | 848/1000 rows were duplicates | Path 3 |

### DS2 Complete Results

| Model | CV Acc | CV F1 | Test Acc | Precision | Recall | F1 | Inf (ms) |
|---|---|---|---|---|---|---|---|
| Baseline (Paper Method) | 0.8942 | 0.7629 | 0.9247 | 0.8170 | 0.9213 | 0.8570 | 3.15 |
| Path 1: 6-Model+NB | **0.8987** | **0.7691** | 0.9140 | 0.7989 | 0.9151 | 0.8410 | 3.87 |
| Path 2: Tuned | 0.8892 | 0.7093 | 0.9032 | 0.7808 | 0.8380 | 0.8050 | 11.16 |
| Path 3a: ADASYN | 0.8751 | 0.6949 | 0.8925 | 0.7618 | 0.8318 | 0.7898 | 12.09 |
| Path 3b: SMOTETomek | 0.8844 | 0.7045 | 0.8817 | 0.7380 | 0.7546 | 0.7458 | 10.71 |
| Path 4: 2-Model | 0.8848 | 0.7072 | **0.9247** | **0.8170** | **0.9213** | **0.8570** | **2.93** |
| Combined 1+2+3 | 0.8939 | 0.7190 | 0.9140 | 0.7989 | 0.9151 | 0.8410 | 11.85 |

---

## Project Structure

```
lung-cancer-replication-improvisation/
├── datasets/
│   ├── LungcancerDs.csv                    # Dataset 1 — multi-class
│   └── SLC_ds.csv                          # Dataset 2 — binary
│
├── task2_replication/
│   ├── Lungcancer_1.ipynb                  # Replication notebook — DS1
│   ├── lungcancer_slc.py                   # Replication script — DS2
│   ├── lung_model.sav                      # Saved trained pipeline
│   ├── lung_selector.sav                   # Saved feature selector
│   └── results_replication/               # Output plots from Task 2
│
├── task3_improvisation/
│   ├── improvisation.py                    # All 4 improvisation paths
│   ├── README_DifferenceLog.md            # What changed vs replication
│   └── results_improved/
│       ├── ds1_results.csv
│       ├── ds2_results.csv
│       ├── fig1_accuracy_comparison.png
│       ├── fig2_ds2_all_metrics.png
│       ├── fig3_ablation_ds2.png
│       ├── fig4_three_way.png
│       └── fig5_confusion_matrix.png
│
├── Replication_Report.pdf                  # Full Task 2 report
├── Improvisation_Report.pdf               # Full Task 3 report
└── README.md                              # This file
```

---

## How to Run Locally

### Requirements

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib
```

### Task 2 — Replication

```bash
# Dataset 1 (Jupyter Notebook)
cd task2_replication
jupyter notebook Lungcancer_1.ipynb

# Dataset 2 (Python script)
python lungcancer_slc.py
```

### Task 3 — Improvisation

```bash
cd task3_improvisation
python improvisation.py
# All 5 figures and 2 CSVs saved to results_improved/
```

---

## Reports

Full written reports are available in this repository:

- 📄 [Replication Report (PDF)](./Replication_Report.pdf)
- 📄 [Improvisation Report (PDF)](./Improvisation_Report.pdf)

---

## Deployment Extension

> **This model has been deployed as a live, interactive web application.**

After completing the academic replication and improvisation, the trained
model was taken out of the notebook and turned into a production-style
system using **FastAPI**, **Streamlit**, **Docker**, and cloud deployment.
The full source code for the deployed system lives in a separate repository:

**👉 [github.com/AhmadAbdullah75/lung-cancer-api](https://github.com/AhmadAbdullah75/lung-cancer-api)**

### What the deployed system provides

**FastAPI backend** exposes a `/predict` REST endpoint. Send a JSON payload
with the 23 clinical/exposure features and receive a prediction
(`Low` / `Medium` / `High`) with class probabilities:

```bash
POST https://lung-cancer-api.fastapicloud.dev/predict

{
  "Age": 45, "Gender": 1, "Air Pollution": 6, "Alcohol use": 5,
  "Dust Allergy": 6, "OccuPational Hazards": 5, "Genetic Risk": 4,
  "chronic Lung Disease": 4, "Balanced Diet": 3, "Obesity": 4,
  "Smoking": 6, "Passive Smoker": 5, "Chest Pain": 5,
  "Coughing of Blood": 4, "Fatigue": 5, "Weight Loss": 3,
  "Shortness of Breath": 5, "Wheezing": 4, "Swallowing Difficulty": 3,
  "Clubbing of Finger Nails": 4, "Frequent Cold": 3, "Dry Cough": 4,
  "Snoring": 3
}

→ { "prediction": "Low", "probability_low": 0.85,
    "probability_medium": 0.10, "probability_high": 0.05 }
```

**Streamlit frontend** provides a browser form where anyone can enter
patient data and see a live prediction with a gauge chart — no code required.

**Docker image** is publicly available on Docker Hub. Run the full API
locally with a single command:

```bash
docker pull ahmadabdullah3027/lung-cancer-api:latest
docker run -p 8000:8000 ahmadabdullah3027/lung-cancer-api:latest
```

### Quick links

| Resource | URL |
|---|---|
| Live Frontend | https://lung-cancer-api.streamlit.app/ |
| API Swagger Docs | https://lung-cancer-api.fastapicloud.dev/docs |
| Docker Hub | https://hub.docker.com/r/ahmadabdullah3027/lung-cancer-api |
| Source Code | https://github.com/AhmadAbdullah75/lung-cancer-api |

---

## Academic Contributions

Three findings from this project that go beyond simple replication:

1. **Data quality exposure** — 84.8% of Dataset 1 (848/1000 rows) consisted
   of exact duplicate records. The paper's reported 99% accuracy was inflated
   by data leakage. The honest post-deduplication accuracy is 95.65%.

2. **Generalisation improvement** — The 6-model ensemble (Path 1) improved
   10-fold cross-validation F1 by +0.62% on Dataset 2, consistently across
   all folds, confirming genuine benefit from ensemble diversity.

3. **Model compression** — The 2-model ensemble (Path 4) achieves identical
   test accuracy (92.47%) with 38.3% faster inference on Dataset 1,
   demonstrating that Logistic Regression contributes negligible predictive
   value relative to the RF+SVM combination.

---

## References

1. Ali T.M., Mir A., Rehman A.U., Humayun M., Shaheen M., Alshammari R.T.S. (2025).
   Revolutionizing Lung Cancer Detection. *BioMed Research International*, 9961773.
   https://doi.org/10.1155/bmri/9961773
2. Official code repository: https://github.com/Azkamir/lungCancer_model
3. Chawla N.V. et al. (2002). SMOTE. *JAIR*, 16, 321–357.
4. Pedregosa F. et al. (2011). Scikit-learn. *JMLR*, 12, 2825–2830.
5. Lemaitre G. et al. (2017). Imbalanced-learn. *JMLR*, 18(17), 1–5.

---

## Author

**Ahmad Abdullah** — [github.com/AhmadAbdullah75](https://github.com/AhmadAbdullah75)

> **Disclaimer:** This is an academic/portfolio project. Predictions are statistical
> outputs from a survey-based ML model, not a clinical diagnosis.
