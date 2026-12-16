"""
cleaner.py
StudentCleaner class: takes the messy raw data and makes it clean
and ready for machine learning. It also keeps an "audit" (record)
of everything it changed.
"""

import os
import json
import numpy as np
import pandas as pd

# Columns that must stay between 0 and 100
PERCENT_COLS = ["attendance_pct", "quiz_avg", "assignment_pct", "midterm_marks", "lab_marks"]
# Columns that can't be negative (but have no upper limit)
NON_NEGATIVE_COLS = ["study_hours_wk", "late_submissions"]
NUMERIC_COLS = PERCENT_COLS + NON_NEGATIVE_COLS


class StudentCleaner:
    def __init__(self, fill_values=None):
        # fill_values = medians/mode learned earlier (used for new batch CSV files)
        self.fill_values = fill_values
        self.audit = {}

    # ---------- Step 1: text cleaning ----------
    def standardize_text(self, df):
        df["student_id"] = df["student_id"].astype(str).str.strip().str.upper()
        # " ai-3a " -> "AI-3A"
        df["section"] = df["section"].astype("string").str.strip().str.upper()
        return df

    # ---------- Step 2: convert to numbers ----------
    def convert_numeric(self, df):
        # errors="coerce" turns text like "N/A" or "missing" into NaN instead of crashing
        for col in NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "at_risk" in df.columns:
            df["at_risk"] = pd.to_numeric(df["at_risk"], errors="coerce")
        return df

    # ---------- Step 3: remove duplicate students ----------
    def remove_duplicates(self, df):
        before = len(df)
        # keep the first row of each student_id
        df = df.drop_duplicates(subset="student_id", keep="first").reset_index(drop=True)
        self.audit["duplicates_removed"] = int(before - len(df))
        return df

    # ---------- Step 4: clip out-of-range values ----------
    def clip_values(self, df):
        clipped = 0
        for col in PERCENT_COLS:
            out_of_range = (df[col] < 0) | (df[col] > 100)
            clipped += int(out_of_range.sum())
            df[col] = df[col].clip(0, 100)
        for col in NON_NEGATIVE_COLS:
            negative = df[col] < 0
            clipped += int(negative.sum())
            df[col] = df[col].clip(lower=0)
        self.audit["values_clipped"] = clipped
        return df

    # ---------- Step 5: fill missing values ----------
    def fill_missing(self, df):
        # Learn medians/mode only the first time (from the main dataset)
        if self.fill_values is None:
            self.fill_values = {col: float(df[col].median()) for col in NUMERIC_COLS}
            self.fill_values["section"] = str(df["section"].mode()[0])

        missing_before = int(df[NUMERIC_COLS + ["section"]].isna().sum().sum())

        # Median is used (not mean) because it is not affected much by extreme values
        for col in NUMERIC_COLS:
            df[col] = df[col].fillna(self.fill_values[col])
        df["section"] = df["section"].fillna(self.fill_values["section"])

        # late_submissions should be a whole number
        df["late_submissions"] = df["late_submissions"].round().astype(int)

        self.audit["missing_filled"] = missing_before
        return df

    # ---------- Step 6: new features ----------
    def add_features(self, df):
        # Average of the four marks columns
        df["avg_score"] = df[["quiz_avg", "assignment_pct", "midterm_marks", "lab_marks"]].mean(axis=1).round(1)
        # 1 if attendance is below 75% (common university rule)
        df["low_attendance_flag"] = (df["attendance_pct"] < 75).astype(int)
        # Count of warning signs (0 to 4)
        df["risk_indicators_count"] = (
            (df["attendance_pct"] < 75).astype(int)
            + (df["avg_score"] < 50).astype(int)
            + (df["late_submissions"] >= 4).astype(int)
            + (df["study_hours_wk"] < 5).astype(int)
        )
        return df

    # ---------- Run everything in order ----------
    def clean(self, df):
        df = df.copy()
        self.audit = {"rows_before": int(len(df))}

        # Check required columns before cleaning
        required = ["student_id", "section"] + NUMERIC_COLS
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            raise ValueError(f"These columns are missing in the CSV: {missing_cols}")

        df = self.standardize_text(df)
        df = self.convert_numeric(df)
        df = self.remove_duplicates(df)
        df = self.clip_values(df)
        df = self.fill_missing(df)
        df = self.add_features(df)

        # Drop rows where the target itself is missing (we can't train on them)
        if "at_risk" in df.columns:
            df = df.dropna(subset=["at_risk"])
            df["at_risk"] = df["at_risk"].astype(int)
            self.audit["at_risk_percent"] = round(float(df["at_risk"].mean() * 100), 1)

        self.audit["rows_after"] = int(len(df))
        return df

    def save(self, df, csv_path="data/cleaned_students.csv", audit_path="artifacts/audit_summary.json"):
        try:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            os.makedirs(os.path.dirname(audit_path), exist_ok=True)
            df.to_csv(csv_path, index=False)
            with open(audit_path, "w") as f:
                json.dump(self.audit, f, indent=4)
            print(f"Cleaned data saved: {csv_path}")
            print(f"Audit saved: {audit_path} -> {self.audit}")
        except OSError as e:
            print("Could not save cleaned files:", e)


if __name__ == "__main__":
    try:
        raw = pd.read_csv("data/raw_students.csv")
    except FileNotFoundError:
        print("Run data_generator.py first.")
    else:
        cleaner = StudentCleaner()
        cleaned = cleaner.clean(raw)
        cleaner.save(cleaned)
