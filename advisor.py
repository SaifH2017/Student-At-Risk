"""
advisor.py
Turns a risk probability into a simple label (High / Medium / Low)
and gives 2-3 practical tips based on the student's weak areas.
"""


def get_risk_level(probability):
    if probability >= 0.6:
        return "High Risk"
    elif probability >= 0.3:
        return "Medium Risk"
    else:
        return "Low Risk"


def get_advice(student):
    """student is a dict (or pandas row) with the feature values."""
    tips = []

    # Check each weak spot one by one (most important first)
    if student["attendance_pct"] < 75:
        tips.append(f"Attendance is {student['attendance_pct']:.0f}%. Try to attend every class and get above 75%.")
    if student["midterm_marks"] < 50:
        tips.append("Midterm score is low. Revise midterm topics and practice past papers before finals.")
    if student["lab_marks"] < 50:
        tips.append("Lab marks are low. Redo the lab tasks and ask the lab instructor for help.")
    if student["late_submissions"] >= 4:
        tips.append(f"{int(student['late_submissions'])} late submissions. Make a weekly plan and start assignments early.")
    if student["quiz_avg"] < 50:
        tips.append("Quiz average is low. Review each lecture on the same day it is taught.")
    if student["study_hours_wk"] < 5:
        tips.append("Study time is under 5 hours a week. Add 1 hour of self-study on most days.")

    if not tips:
        tips.append("Good performance overall. Keep up the same routine.")

    # Only show the top 3 tips so it stays short
    return tips[:3]


if __name__ == "__main__":
    example = {"attendance_pct": 62, "midterm_marks": 41, "lab_marks": 70,
               "late_submissions": 5, "quiz_avg": 55, "study_hours_wk": 4}
    print(get_risk_level(0.72))
    for tip in get_advice(example):
        print("-", tip)
