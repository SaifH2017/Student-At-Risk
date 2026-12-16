"""
main.py
Runs the full project in order:
generate data -> clean -> train & compare models -> make charts
"""

import os
import sys
import joblib
# Make sure Python can find the src folder
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from advisor import get_advice, get_risk_level
from cleaner import StudentCleaner
from data_generator import save_raw_data
from plots import (
    plot_class_and_attendance,
    plot_confusion_and_threshold,
    plot_model_comparison,
)
from trainer import RiskModelTrainer


def main():
    # Run from the project folder so all relative paths work
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("=== Step 1: Generate data ===")
    raw_df = save_raw_data("data/raw_students.csv")

    print("\n=== Step 2: Clean data ===")
    cleaner = StudentCleaner()
    clean_df = cleaner.clean(raw_df)
    cleaner.save(clean_df, "data/cleaned_students.csv", "artifacts/audit_summary.json")

    print("\n=== Step 3: Train models ===")
    trainer = RiskModelTrainer(fn_cost=5, fp_cost=1)
    bundle = trainer.run(clean_df)
    # Save fill values too, so new CSV files are cleaned the same way
    bundle["fill_values"] = cleaner.fill_values
    joblib.dump(bundle, "artifacts/risk_model_bundle.joblib")

    print("\n=== Step 4: Charts ===")
    plot_class_and_attendance(clean_df)
    plot_model_comparison(bundle["cv_table"])
    plot_confusion_and_threshold(bundle)

    print("\n=== Step 5: Example advice for one student ===")
    student = clean_df.iloc[0]
    prob = bundle["model"].predict_proba(clean_df[bundle["features"]].iloc[[0]])[0, 1]
    print(f"{student['student_id']}: probability {prob:.2f} -> {get_risk_level(prob)}")
    for tip in get_advice(student):
        print("  -", tip)

    print("\nDone. Now run:  streamlit run app/gui_dashboard.py")


if __name__ == "__main__":
    main()
