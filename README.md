# Lung Cancer Detection — Research Paper Replication & Improvisation

## Original Paper
**Title:** Revolutionizing Lung Cancer Detection: A High-Accuracy Machine Learning Framework for Early Diagnosis  
**Authors:** Tahir Muhammad Ali, Azka Mir, Attique Ur Rehman, Mamoona Humayun, Momina Shaheen, Rafeef T.S. Alshammari  
**Journal:** BioMed Research International (Wiley), 2025  
**DOI:** 10.1155/bmri/9961773  
**GitHub (Authors):** https://github.com/Azkamir/lungCancer_model  

## Assignment
**Course:** Data Science  
**Students:** Ahmad Abdullah & Muhammad Mubeen  
**Task 2:** Replication — Reproduce original paper results  
**Task 3:** Improvisation — Improve upon original methodology  

## Project Structure
LUNGCANCER_REPLICATION_Assignment/
├── datasets/               Dataset 1 and Dataset 2 CSV files
├── task2_replication/      Original replication code and saved models
│   └── results_replication/ Output plots and metrics from Task 2
├── task3_improvisation/    Improvisation code (4 paths)
│   └── results_improved/   Output plots and metrics from Task 3
├── paper/                  Original paper PDF
└── README.md               This file
└──Replication_Report.pdf
└──Improvisation_Report.pdf

## Reports
- [Replication Report (PDF)](./Replication_Report.pdf)
- [Improvisation Report (PDF)](./Improvisation_Report.pdf)

## Task 2 Results (Replication)
| Dataset | Paper Reported | Replicated |
|---------|---------------|------------|
| Dataset 1 (multi-class) | 99.0% | 100.0% |
| Dataset 2 (binary) | 92.5% | 92.47% |

## Task 3 Results (Improvisation)
| Dataset | Paper | Task 2 | Best Improved | Path Used |
|---------|-------|--------|---------------|-----------|
| DS1 | 99.0% | 100.0% | 95.65%* | Path 3: Dedup |
| DS2 | 92.5% | 92.47% | 92.47% | Path 1+3: KNN+ADASYN |

*Note: DS1 accuracy dropped after removing 848 duplicate rows — this is more honest and reflects true generalization.

## How to Run Task 3
```bash
cd task3_improvisation
python improvisation.py
```

## Requirements
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
joblib
