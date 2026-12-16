"""
data_generator.py
Creates a synthetic (fake) student dataset with some messy values,
so that we can practice data cleaning before training models.
"""

import os
import numpy as np
import pandas as pd


def generate_student_data(n_students=800, n_duplicates=10, random_state=42):
    # Fixed random seed so we get the SAME data every time we run
    rng = np.random.default_rng(random_state)

    # ---------- 1. Basic columns ----------
    student_ids = [f"S-{1001 + i}" for i in range(n_students)]   # S-1001 ... S-1800

    # Messy section names on purpose (extra spaces, mixed casing)
    section_options = ["AI-3A", "AI-3B", "CS-3A", " ai-3a ", "ai-3b", "CS-3A ", " cs-3a"]
    sections = rng.choice(section_options, size=n_students)

    # Study hours per week (most students study 3 to 15 hours)
    study_hours = np.clip(rng.normal(8, 3.5, n_students), 0, 25)

    # Attendance depends a little on study habits (real-life link)
    attendance = np.clip(rng.normal(70 + study_hours * 1.5, 12), 20, 100)

    # Marks depend on attendance and study hours + some random noise
    base = 0.45 * attendance + 2.0 * study_hours
    quiz_avg = np.clip(base + rng.normal(5, 12, n_students), 0, 100)
    assignment_pct = np.clip(base + rng.normal(15, 12, n_students), 0, 100)
    midterm_marks = np.clip(base + rng.normal(0, 14, n_students), 0, 100)
    lab_marks = np.clip(base + rng.normal(12, 11, n_students), 0, 100)

    # Students who study less usually submit more work late
    late_submissions = rng.poisson(np.clip(6 - study_hours * 0.4, 0.5, None))

    df = pd.DataFrame({
        "student_id": student_ids,
        "section": sections,
        "attendance_pct": attendance.round(1),
        "quiz_avg": quiz_avg.round(1),
        "assignment_pct": assignment_pct.round(1),
        "midterm_marks": midterm_marks.round(1),
        "lab_marks": lab_marks.round(1),
        "study_hours_wk": study_hours.round(1),
        "late_submissions": late_submissions,
    })

    # ---------- 2. Target column: at_risk ----------
    # A simple "risk score": low marks, low attendance, many late submissions = more risk
    avg_marks = (quiz_avg + assignment_pct + midterm_marks + lab_marks) / 4
    risk_score = (
        -0.06 * avg_marks
        - 0.04 * attendance
        + 0.25 * late_submissions
        + rng.normal(0, 0.6, n_students)   # noise so the problem is not too easy
    )
    # Top ~27% highest risk scores are marked as at risk (1)
    cutoff = np.quantile(risk_score, 0.73)
    df["at_risk"] = (risk_score >= cutoff).astype(int)

    # ---------- 3. Add messiness ----------
    # Convert numeric columns to "object" type so we can put text like "N/A" in them
    messy_cols = ["attendance_pct", "quiz_avg", "assignment_pct",
                  "midterm_marks", "lab_marks", "study_hours_wk"]
    for col in messy_cols:
        df[col] = df[col].astype(object)

        # (a) about 3% real missing values
        nan_rows = rng.choice(n_students, size=int(0.03 * n_students), replace=False)
        df.loc[nan_rows, col] = np.nan

        # (b) a few text values like "N/A" or "missing"
        text_rows = rng.choice(n_students, size=5, replace=False)
        df.loc[text_rows, col] = rng.choice(["N/A", "missing", ""], size=5)

        # (c) a few impossible values (negative or above 100)
        bad_rows = rng.choice(n_students, size=4, replace=False)
        df.loc[bad_rows, col] = rng.choice([-5, -12, 105, 120], size=4)

    # Missing section for a few students
    df.loc[rng.choice(n_students, size=6, replace=False), "section"] = np.nan

    # A few negative late submissions (typing mistakes)
    df.loc[rng.choice(n_students, size=3, replace=False), "late_submissions"] = -1

    # ---------- 4. Duplicate rows ----------
    dup_rows = df.sample(n=n_duplicates, random_state=random_state)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle the rows so duplicates are not all at the bottom
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


def save_raw_data(path="data/raw_students.csv"):
    df = generate_student_data()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Raw data saved: {path}  ({len(df)} rows)")
    except OSError as e:
        print("Could not save raw data:", e)
    return df


if __name__ == "__main__":
    save_raw_data()
