# Student At-Risk Prediction

A small machine learning project that predicts whether a student is "at risk"
(likely to fail / struggle) from attendance, marks, study hours and late submissions.
It also gives simple advice for each student and has a Streamlit dashboard.

## Folder structure

```
student_risk_ccp/
├── main.py                  # runs the whole pipeline
├── requirements.txt
├── sample_batch.csv         # test file for the Batch CSV tab
├── .streamlit/config.toml   # dark theme for the dashboard
├── src/
│   ├── data_generator.py    # makes synthetic messy data
│   ├── cleaner.py           # StudentCleaner class
│   ├── trainer.py           # RiskModelTrainer class
│   ├── advisor.py           # risk level + tips
│   └── plots.py             # 3 charts (300 DPI)
├── app/
│   └── gui_dashboard.py     # Streamlit dashboard (4 tabs)
├── data/                    # created by main.py
└── artifacts/               # created by main.py (model, audit, charts)
```

## How to run

Open a terminal inside the `student_risk_ccp` folder:

```
pip install -r requirements.txt
python main.py
streamlit run app/gui_dashboard.py
```

`main.py` must run first, because it creates the model file the dashboard needs.

## Pipeline

1. **Generate** 800 students (+10 duplicate rows) with messy values.
2. **Clean**: fix text, convert to numbers, remove duplicates, clip out-of-range values,
   fill missing values, add 3 features (`avg_score`, `low_attendance_flag`, `risk_indicators_count`).
3. **Split** 80% train / 20% test (stratified).
4. **Compare** 4 models with 5-fold StratifiedKFold on the training data.
5. **Pick** the best model by F1 (then recall), choose a threshold by lowest cost, test once on the test set.
6. **Save** the model bundle and charts; the dashboard loads them.

## Results (from one run)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.889 | 0.836 | 0.733 | 0.780 |
| Gaussian NB | 0.864 | 0.723 | 0.815 | 0.764 |
| KNN (k=7) | 0.856 | 0.758 | 0.693 | 0.723 |
| Decision Tree | 0.834 | 0.703 | 0.687 | 0.691 |

Best model: Logistic Regression. With the cost-based threshold (0.15) on the test set:
recall 0.98, precision 0.65 (1 at-risk student missed, 23 extra warnings).

## Viva Notes

**Why StratifiedKFold instead of plain KFold?**
Only ~27% of students are at risk. Plain KFold can, by chance, make a fold with very few
at-risk students, so the scores jump around. StratifiedKFold keeps ~27% at-risk in every fold,
so each fold is a fair test.

**Why is scaling inside the Pipeline?**
If we scale the full data first, the scaler sees the mean and std of the validation/test rows too.
That is data leakage: the model gets a small hint about data it should not have seen.
Inside a Pipeline the scaler is fitted only on the training part of each fold.
(Decision Tree and Naive Bayes don't need scaling; Logistic Regression and KNN do.)

**Why not accuracy alone?**
A model that says "not at risk" for everyone gets ~73% accuracy and catches nobody.
Recall tells us how many at-risk students we actually caught; F1 balances recall and precision.

**Recall vs false positives (the threshold)**
Cost = FN x 5 + FP x 1, because missing a struggling student is worse than an extra warning.
Lower threshold: more students flagged, higher recall, but more false alarms.
Higher threshold: fewer warnings, but more at-risk students missed.
The threshold is chosen using cross-validated predictions on the training data, so the test set stays unseen.

**Honest limitations**
- The data is synthetic (made by code), so results look better than real life would.
- Medians for filling missing values are calculated on the full dataset before the split (a small leak; fine for learning, should be fixed for real use).
- Advice rules are simple if-else rules, not expert advice.
- Real institutional data and teacher feedback are needed before using this for real students.
