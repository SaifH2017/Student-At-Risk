"""
trainer.py
RiskModelTrainer class: compares 4 classification models, picks the best
one, tests it on unseen data, and finds a good probability threshold.
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FEATURES = [
    "attendance_pct", "quiz_avg", "assignment_pct", "midterm_marks", "lab_marks",
    "study_hours_wk", "late_submissions",
    "avg_score", "low_attendance_flag", "risk_indicators_count",
]
TARGET = "at_risk"


class RiskModelTrainer:
    def __init__(self, fn_cost=5, fp_cost=1):
        # Missing an at-risk student (False Negative) is worse than an extra warning (False Positive)
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost

        # Scaling is put INSIDE a Pipeline, so the scaler learns mean/std only from
        # the training part of each fold. This avoids data leakage.
        # Logistic Regression and KNN need scaling (KNN uses distances).
        # Decision Tree and Naive Bayes don't need scaling.
        self.models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "KNN (k=7)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7)),
            ]),
            "Gaussian NB": GaussianNB(),
        }
        # StratifiedKFold keeps the same at-risk ratio (~27%) in every fold
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ---------- 1. Train / test split ----------
    def split_data(self, df):
        X = df[FEATURES]
        y = df[TARGET]
        # stratify=y -> train and test both keep the same class balance
        # Test set (20%) is kept aside and NOT touched until the very end
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # ---------- 2. Compare 4 models with cross-validation ----------
    def compare_models(self, X_train, y_train):
        scoring = ["accuracy", "precision", "recall", "f1"]
        rows = []
        for name, model in self.models.items():
            scores = cross_validate(model, X_train, y_train, cv=self.cv, scoring=scoring)
            rows.append({
                "Model": name,
                "Accuracy": scores["test_accuracy"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
                "F1": scores["test_f1"].mean(),
                "F1 Std": scores["test_f1"].std(),
            })
        table = pd.DataFrame(rows).round(3)
        # Best model = highest F1, and if tied, highest Recall
        table = table.sort_values(["F1", "Recall"], ascending=False).reset_index(drop=True)
        return table

    # ---------- 3. Threshold tuning ----------
    def threshold_table(self, y_true, probs):
        rows = []
        for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
            preds = (probs >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            rows.append({
                "Threshold": t,
                "FN": int(fn),
                "FP": int(fp),
                "Recall": round(recall_score(y_true, preds, zero_division=0), 3),
                "Precision": round(precision_score(y_true, preds, zero_division=0), 3),
                "Cost": int(fn * self.fn_cost + fp * self.fp_cost),
            })
        return pd.DataFrame(rows)

    # ---------- 4. Full training process ----------
    def run(self, df, bundle_path="artifacts/risk_model_bundle.joblib"):
        X_train, X_test, y_train, y_test = self.split_data(df)
        print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}")

        cv_table = self.compare_models(X_train, y_train)
        print("\n5-Fold CV comparison (training data only):")
        print(cv_table.to_string(index=False))

        best_name = cv_table.loc[0, "Model"]
        print(f"\nBest model: {best_name}")

        # clone() gives a fresh, untrained copy of the best model
        best_model = clone(self.models[best_name])

        # Pick the threshold using out-of-fold probabilities on the TRAINING data,
        # so the test set stays completely unseen.
        oof_probs = cross_val_predict(best_model, X_train, y_train, cv=self.cv, method="predict_proba")[:, 1]
        train_thr_table = self.threshold_table(y_train, oof_probs)
        best_threshold = float(train_thr_table.loc[train_thr_table["Cost"].idxmin(), "Threshold"])
        print(f"Best threshold (lowest cost on training folds): {best_threshold}")

        # Now train on all training data and check the held-out test set
        best_model.fit(X_train, y_train)
        test_probs = best_model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= best_threshold).astype(int)

        test_metrics = {
            "accuracy": round(accuracy_score(y_test, test_preds), 3),
            "precision": round(precision_score(y_test, test_preds, zero_division=0), 3),
            "recall": round(recall_score(y_test, test_preds, zero_division=0), 3),
            "f1": round(f1_score(y_test, test_preds, zero_division=0), 3),
            "confusion_matrix": confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist(),
        }
        print("\nTest set results:", test_metrics)

        # Note: with ~27% at-risk students, a model that says "not at risk" for everyone
        # still gets ~73% accuracy but catches ZERO at-risk students.
        # That's why we look at recall and F1, not only accuracy.

        bundle = {
            "model": best_model,
            "model_name": best_name,
            "features": FEATURES,
            "threshold": best_threshold,
            "fn_cost": self.fn_cost,
            "fp_cost": self.fp_cost,
            "cv_table": cv_table,
            "test_metrics": test_metrics,
            "test_probs": test_probs,
            "y_test": y_test.to_numpy(),
            "test_threshold_table": self.threshold_table(y_test, test_probs),
        }
        try:
            os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
            joblib.dump(bundle, bundle_path)
            cv_table.to_csv("artifacts/model_comparison.csv", index=False)
            print(f"Model bundle saved: {bundle_path}")
        except OSError as e:
            print("Could not save model bundle:", e)
        return bundle
