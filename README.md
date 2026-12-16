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

