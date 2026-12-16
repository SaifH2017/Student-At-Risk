"""
gui_dashboard.py
Modern CSV-driven Streamlit dashboard for Student Risk Early Warning System.
Starts with no student data loaded; all results, advice, and charts are
generated dynamically from the CSV file uploaded by the user.

Run from the project folder:
    streamlit run app/gui_dashboard.py
"""

import io
import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import confusion_matrix, recall_score, precision_score

# Allow imports from src/
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_DIR, "src"))

from cleaner import StudentCleaner, NUMERIC_COLS
from advisor import get_risk_level, get_advice
from data_generator import save_raw_data
from trainer import RiskModelTrainer

ARTIFACTS_DIR = os.path.join(PROJECT_DIR, "artifacts")
BUNDLE_PATH = os.path.join(ARTIFACTS_DIR, "risk_model_bundle.joblib")

st.set_page_config(
    page_title="Student Risk Early Warning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Theme & Custom CSS ----------------
DARK_BG = "#0f172a"
CARD_BG = "#1e293b"
BORDER = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"

RISK_COLORS = {
    "High Risk": "#ef4444",
    "Medium Risk": "#f59e0b",
    "Low Risk": "#10b981",
}

st.markdown(
    f"""
<style>
    .stApp {{
        background-color: {DARK_BG};
        color: {TEXT_PRIMARY};
    }}
    section[data-testid="stSidebar"] {{
        background-color: #0b1220;
        border-right: 1px solid {BORDER};
    }}
    .hero-banner {{
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 55%, #172554 100%);
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }}
    .hero-title {{
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.02em;
    }}
    .hero-subtitle {{
        margin: 6px 0 0 0;
        font-size: 0.95rem;
        color: {TEXT_MUTED};
    }}
    .kpi-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-top: 3px solid var(--accent, #60a5fa);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    }}
    .kpi-label {{
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {TEXT_MUTED};
        margin: 0;
    }}
    .kpi-value {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        margin: 6px 0 2px 0;
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin: 0;
    }}
    .empty-state {{
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1.5px dashed #475569;
        border-radius: 16px;
        padding: 40px 28px;
        text-align: center;
        margin: 12px 0 20px 0;
    }}
    .empty-state h3 {{
        margin: 0 0 8px 0;
        color: {TEXT_PRIMARY};
        font-size: 1.35rem;
    }}
    .empty-state p {{
        margin: 0 auto 14px auto;
        max-width: 640px;
        color: {TEXT_MUTED};
        font-size: 0.95rem;
        line-height: 1.5;
    }}
    .col-pill {{
        display: inline-block;
        background: #0f172a;
        border: 1px solid {BORDER};
        color: #93c5fd;
        font-family: monospace;
        font-size: 0.78rem;
        padding: 4px 10px;
        border-radius: 999px;
        margin: 3px;
    }}
    .badge {{
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        color: #ffffff;
        vertical-align: middle;
    }}
    .audit-strip {{
        background: #111c33;
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 10px 16px;
        font-size: 0.86rem;
        color: #cbd5e1;
        margin-bottom: 14px;
    }}
    .inspector-box {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 20px 22px;
        margin-top: 8px;
    }}
    .advice-item {{
        background: #0f172a;
        border-left: 3px solid #60a5fa;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        color: #e2e8f0;
        font-size: 0.92rem;
    }}
    div[data-testid="stTabs"] button {{
        font-weight: 600;
    }}
</style>
""",
    unsafe_allow_html=True,
)


def kpi_card(label, value, sub="", accent="#60a5fa"):
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <p class="kpi-label">{label}</p>
            <p class="kpi-value">{value}</p>
            <p class="kpi-sub">{sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_bundle():
    if not os.path.exists(BUNDLE_PATH):
        return None
    return joblib.load(BUNDLE_PATH)


def train_model_bundle_on_demand():
    """Trains and saves the model bundle without loading any student data into the UI."""
    os.chdir(PROJECT_DIR)
    raw_df = save_raw_data(os.path.join(PROJECT_DIR, "data", "raw_students.csv"))
    cleaner = StudentCleaner()
    clean_df = cleaner.clean(raw_df)
    cleaner.save(
        clean_df,
        os.path.join(PROJECT_DIR, "data", "cleaned_students.csv"),
        os.path.join(ARTIFACTS_DIR, "audit_summary.json"),
    )
    trainer = RiskModelTrainer(fn_cost=5, fp_cost=1)
    bundle = trainer.run(clean_df, bundle_path=BUNDLE_PATH)
    bundle["fill_values"] = cleaner.fill_values
    joblib.dump(bundle, BUNDLE_PATH)
    load_model_bundle.clear()
    return bundle


# ---------------- Matplotlib Dark Theme Helpers ----------------
def _style_dark_ax(ax, grid_axis="y"):
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color(TEXT_PRIMARY)
    ax.title.set_fontsize(11.5)
    ax.title.set_fontweight("bold")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(BORDER)
    if grid_axis:
        ax.grid(axis=grid_axis, color=BORDER, alpha=0.55, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)


def make_risk_overview_chart(df, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=CARD_BG)

    # Left: Risk Level Breakdown
    order = ["High Risk", "Medium Risk", "Low Risk"]
    counts = [int((df["risk_level"] == lvl).sum()) for lvl in order]
    colors = [RISK_COLORS[lvl] for lvl in order]
    bars = axes[0].bar(order, counts, color=colors, width=0.52, edgecolor="none")
    total = max(len(df), 1)
    max_c = max(counts) if counts else 1
    axes[0].set_ylim(0, max_c * 1.22 + 1)
    for bar, c in zip(bars, counts):
        pct = c / total * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            c + max_c * 0.03 + 0.15,
            f"{c} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_title("Risk Level Breakdown (Uploaded CSV)")
    axes[0].set_ylabel("Students")
    _style_dark_ax(axes[0], "y")

    # Right: Probability Distribution + Threshold Line
    probs = df["risk_probability"].values
    bins = np.linspace(0, 1, 15)
    axes[1].hist(probs, bins=bins, color="#38bdf8", edgecolor=DARK_BG, alpha=0.88)
    axes[1].axvline(threshold, color="#f43f5e", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.2f})")
    axes[1].set_title("Predicted Risk Probability Distribution")
    axes[1].set_xlabel("Risk Probability")
    axes[1].set_ylabel("Students")
    axes[1].set_xlim(0, 1)
    leg = axes[1].legend(frameon=False, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    _style_dark_ax(axes[1], "y")

    fig.tight_layout(pad=1.6)
    return fig


def make_attendance_score_and_section_chart(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), facecolor=CARD_BG)

    # Left: Attendance vs Avg Score scatter colored by Risk Level
    for lvl in ["Low Risk", "Medium Risk", "High Risk"]:
        sub = df[df["risk_level"] == lvl]
        if not sub.empty:
            axes[0].scatter(
                sub["attendance_pct"],
                sub["avg_score"],
                color=RISK_COLORS[lvl],
                label=lvl,
                alpha=0.85,
                s=55,
                edgecolors=DARK_BG,
                linewidth=0.6,
            )
    axes[0].axvline(75, color="#94a3b8", linestyle="--", linewidth=1.2)
    axes[0].axhline(50, color="#94a3b8", linestyle=":", linewidth=1.2)
    axes[0].set_xlim(0, 105)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Attendance vs. Average Score")
    axes[0].set_xlabel("Attendance (%)")
    axes[0].set_ylabel("Average Score (%)")
    leg = axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    _style_dark_ax(axes[0], "both")

    # Right: Section-wise Risk Stacked Bar
    sec_ct = pd.crosstab(df["section"], df["risk_level"])
    for lvl in ["High Risk", "Medium Risk", "Low Risk"]:
        if lvl not in sec_ct.columns:
            sec_ct[lvl] = 0
    sec_ct = sec_ct[["High Risk", "Medium Risk", "Low Risk"]]
    sec_ct = sec_ct.loc[sec_ct.sum(axis=1).sort_values(ascending=True).index]

    y_pos = np.arange(len(sec_ct))
    left_vals = np.zeros(len(sec_ct))
    for lvl in ["High Risk", "Medium Risk", "Low Risk"]:
        vals = sec_ct[lvl].values
        axes[1].barh(y_pos, vals, left=left_vals, color=RISK_COLORS[lvl], height=0.58, label=lvl)
        left_vals += vals
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sec_ct.index)
    axes[1].set_title("Section-wise Risk Distribution")
    axes[1].set_xlabel("Number of Students")
    leg2 = axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    for txt in leg2.get_texts():
        txt.set_color(TEXT_PRIMARY)
    _style_dark_ax(axes[1], "x")

    fig.tight_layout(pad=1.6)
    return fig


def make_warning_indicators_and_metrics_chart(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=CARD_BG)

    # Left: Warning Triggers Count in Uploaded CSV
    triggers = {
        "Attendance < 75%": int((df["attendance_pct"] < 75).sum()),
        "Avg Score < 50%": int((df["avg_score"] < 50).sum()),
        "Late Subm. >= 4": int((df["late_submissions"] >= 4).sum()),
        "Study Hrs < 5/wk": int((df["study_hours_wk"] < 5).sum()),
    }
    labels = list(triggers.keys())
    vals = list(triggers.values())
    y_pos = np.arange(len(labels))
    bar_colors = ["#f43f5e", "#f59e0b", "#a855f7", "#38bdf8"]
    bars = axes[0].barh(y_pos, vals, color=bar_colors, height=0.55)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels)
    max_v = max(vals) if vals else 1
    axes[0].set_xlim(0, max_v * 1.22 + 1)
    for bar, v in zip(bars, vals):
        axes[0].text(
            v + max_v * 0.03 + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{v}",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_title("Early-Warning Triggers in Uploaded Batch")
    axes[0].set_xlabel("Students Triggering Condition")
    _style_dark_ax(axes[0], "x")

    # Right: Average Marks Breakdown by Risk Level
    score_cols = ["attendance_pct", "quiz_avg", "assignment_pct", "midterm_marks", "lab_marks"]
    pretty_cols = ["Attend.", "Quiz", "Assign.", "Midterm", "Lab"]
    x = np.arange(len(score_cols))
    width = 0.25
    present_levels = [lvl for lvl in ["Low Risk", "Medium Risk", "High Risk"] if (df["risk_level"] == lvl).any()]
    for idx, lvl in enumerate(present_levels):
        means = [df[df["risk_level"] == lvl][c].mean() for c in score_cols]
        offset = (idx - (len(present_levels) - 1) / 2) * width
        axes[1].bar(x + offset, means, width=width * 0.92, label=lvl, color=RISK_COLORS[lvl])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pretty_cols)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Mean Performance Profile by Risk Level")
    axes[1].set_ylabel("Mean Value (%)")
    leg = axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    _style_dark_ax(axes[1], "y")

    fig.tight_layout(pad=1.6)
    return fig


def make_student_profile_chart(student_row):
    fig, ax = plt.subplots(figsize=(6.2, 3.6), facecolor=CARD_BG)
    metrics = [
        ("Attendance", student_row["attendance_pct"]),
        ("Quiz Avg", student_row["quiz_avg"]),
        ("Assignment", student_row["assignment_pct"]),
        ("Midterm", student_row["midterm_marks"]),
        ("Lab Marks", student_row["lab_marks"]),
        ("Avg Score", student_row["avg_score"]),
    ]
    labels = [m[0] for m in metrics]
    vals = [float(m[1]) for m in metrics]
    colors = ["#ef4444" if v < 50 else ("#f59e0b" if v < 75 else "#10b981") for v in vals]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.55)
    ax.axvline(75, color="#60a5fa", linestyle="--", linewidth=1.2, label="75% Target")
    ax.axvline(50, color="#f43f5e", linestyle=":", linewidth=1.2, label="50% Pass Line")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 112)
    for bar, v in zip(bars, vals):
        ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title(f"Performance Profile — {student_row['student_id']} ({student_row['section']})")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=8)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    _style_dark_ax(ax, "x")
    fig.tight_layout(pad=1.2)
    return fig


# ---------------- Hero Header ----------------
bundle = load_model_bundle()

st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">🎓 Student Risk Early Warning System</h1>
        <p class="hero-subtitle">Upload a student CSV file to clean records, predict dropout/failure risk, generate live visual analytics, and get personalized intervention advice.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Handle missing model bundle gracefully without loading any student data
if bundle is None:
    st.warning("Trained model bundle (`artifacts/risk_model_bundle.joblib`) was not found yet.")
    if st.button("⚡ Initialize & Train Model Now", type="primary"):
        with st.spinner("Training model pipeline (no student data will be pre-loaded in the dashboard)..."):
            bundle = train_model_bundle_on_demand()
        st.success("Model trained and ready! Upload your CSV file below.")
        st.rerun()
    st.stop()

model = bundle["model"]
features = bundle["features"]
default_threshold = float(bundle["threshold"])

# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("📂 Upload Student CSV")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a CSV containing student attendance, marks, study hours, and late submissions.",
    )

    # Blank CSV template (headers only — zero student data)
    template_cols = ["student_id", "section"] + NUMERIC_COLS
    template_csv = ",".join(template_cols) + "\n"
    st.download_button(
        "📄 Download Blank CSV Template",
        data=template_csv,
        file_name="student_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()
    st.subheader("⚙️ Prediction Settings")
    active_threshold = st.slider(
        "Risk Flag Threshold",
        min_value=0.10,
        max_value=0.90,
        value=default_threshold,
        step=0.05,
        help="Students with predicted risk probability >= threshold are flagged as at-risk.",
    )
    st.caption(
        f"**Active Model:** {bundle['model_name']}  \n"
        f"**Default Cost-Optimal Threshold:** {default_threshold:.2f}"
    )

# ---------------- Main Tabs ----------------
tab_batch, tab_single, tab_model = st.tabs(
    ["📊 CSV Analysis & Graphs", "🧪 Single Student Simulator", "🧠 Model Performance"]
)

# ================= TAB 1: CSV ANALYSIS & GRAPHS =================
with tab_batch:
    if uploaded_file is None:
        st.markdown(
            """
            <div class="empty-state">
                <h3>No Student Data Loaded Yet</h3>
                <p>This dashboard starts completely empty. Upload your student CSV file using the sidebar (or below) to run data cleaning, predict at-risk students, and generate all charts dynamically from your file.</p>
                <div>
                    <span class="col-pill">student_id</span>
                    <span class="col-pill">section</span>
                    <span class="col-pill">attendance_pct</span>
                    <span class="col-pill">quiz_avg</span>
                    <span class="col-pill">assignment_pct</span>
                    <span class="col-pill">midterm_marks</span>
                    <span class="col-pill">lab_marks</span>
                    <span class="col-pill">study_hours_wk</span>
                    <span class="col-pill">late_submissions</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        inline_upload = st.file_uploader(
            "Or drop your student CSV file right here",
            type=["csv"],
            key="inline_csv_uploader",
        )
        if inline_upload is not None:
            uploaded_file = inline_upload

    if uploaded_file is not None:
        try:
            raw_batch = pd.read_csv(uploaded_file)
            cleaner = StudentCleaner(fill_values=bundle.get("fill_values"))
            clean_batch = cleaner.clean(raw_batch)

            probs = model.predict_proba(clean_batch[features])[:, 1]
            clean_batch["risk_probability"] = np.round(probs, 3)
            clean_batch["flagged"] = (clean_batch["risk_probability"] >= active_threshold).astype(int)
            clean_batch["risk_level"] = clean_batch["risk_probability"].apply(get_risk_level)
            clean_batch["top_advice"] = clean_batch.apply(lambda r: " | ".join(get_advice(r)), axis=1)

            total_students = len(clean_batch)
            flagged_count = int(clean_batch["flagged"].sum())
            flagged_pct = (flagged_count / total_students * 100) if total_students else 0.0
            high_count = int((clean_batch["risk_level"] == "High Risk").sum())
            med_count = int((clean_batch["risk_level"] == "Medium Risk").sum())
            low_count = int((clean_batch["risk_level"] == "Low Risk").sum())
            mean_att = clean_batch["attendance_pct"].mean()
            mean_score = clean_batch["avg_score"].mean()

            # Audit Strip
            aud = cleaner.audit
            st.markdown(
                f"""
                <div class="audit-strip">
                    <strong>🧹 Data Cleaning Audit ({uploaded_file.name}):</strong>
                    Rows Uploaded: <b>{aud.get('rows_before', total_students)}</b> &nbsp;|&nbsp;
                    Clean Rows: <b>{aud.get('rows_after', total_students)}</b> &nbsp;|&nbsp;
                    Duplicates Removed: <b>{aud.get('duplicates_removed', 0)}</b> &nbsp;|&nbsp;
                    Out-of-Range Clipped: <b>{aud.get('values_clipped', 0)}</b> &nbsp;|&nbsp;
                    Missing Values Filled: <b>{aud.get('missing_filled', 0)}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # KPI Row
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                kpi_card("Total Students", f"{total_students}", "From uploaded CSV", "#60a5fa")
            with k2:
                kpi_card("Flagged At-Risk", f"{flagged_count}", f"{flagged_pct:.1f}% at ≥ {active_threshold:.2f}", "#ef4444")
            with k3:
                kpi_card("High / Med / Low", f"{high_count} / {med_count} / {low_count}", "Risk tier split", "#f59e0b")
            with k4:
                kpi_card("Avg Attendance", f"{mean_att:.1f}%", "Target ≥ 75%", "#38bdf8")
            with k5:
                kpi_card("Avg Score", f"{mean_score:.1f}%", "Quiz, Assign, Mid, Lab", "#10b981")

            # Live Charts Generated From Uploaded CSV
            st.subheader("📈 Dynamic Visual Analytics (Generated from Uploaded CSV)")
            fig1 = make_risk_overview_chart(clean_batch, active_threshold)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

            fig2 = make_attendance_score_and_section_chart(clean_batch)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

            fig3 = make_warning_indicators_and_metrics_chart(clean_batch)
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)

            # Filterable Results Table
            st.subheader("📋 Student Risk Predictions & Advice")
            f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
            with f1:
                sections = ["All"] + sorted(clean_batch["section"].dropna().unique().tolist())
                sel_section = st.selectbox("Filter by Section", sections)
            with f2:
                risk_opts = ["All", "Flagged Only", "High Risk", "Medium Risk", "Low Risk"]
                sel_risk = st.selectbox("Filter by Risk", risk_opts)
            with f3:
                search_id = st.text_input("Search Student ID", placeholder="e.g. S-1248").strip().upper()

            view_df = clean_batch.copy()
            if sel_section != "All":
                view_df = view_df[view_df["section"] == sel_section]
            if sel_risk == "Flagged Only":
                view_df = view_df[view_df["flagged"] == 1]
            elif sel_risk != "All":
                view_df = view_df[view_df["risk_level"] == sel_risk]
            if search_id:
                view_df = view_df[view_df["student_id"].str.contains(search_id, na=False)]

            view_df = view_df.sort_values("risk_probability", ascending=False)
            display_cols = [
                "student_id", "section", "attendance_pct", "avg_score",
                "late_submissions", "study_hours_wk", "risk_probability", "risk_level", "flagged", "top_advice"
            ]
            st.dataframe(view_df[display_cols], use_container_width=True, hide_index=True)

            # Export Results
            st.download_button(
                "⬇️ Download Full Results CSV",
                data=clean_batch.to_csv(index=False),
                file_name="student_risk_results.csv",
                mime="text/csv",
                type="primary",
            )

            # Individual Student Drill-Down from Uploaded CSV
            st.divider()
            st.subheader("🔍 Individual Student Inspector")
            student_ids = clean_batch.sort_values("risk_probability", ascending=False)["student_id"].tolist()
            if student_ids:
                selected_sid = st.selectbox("Select a student from the uploaded CSV", student_ids)
                s_row = clean_batch[clean_batch["student_id"] == selected_sid].iloc[0]
                s_prob = float(s_row["risk_probability"])
                s_lvl = s_row["risk_level"]
                s_color = RISK_COLORS[s_lvl]

                ins_left, ins_right = st.columns([1.15, 1])
                with ins_left:
                    fig_ind = make_student_profile_chart(s_row)
                    st.pyplot(fig_ind, use_container_width=True)
                    plt.close(fig_ind)
                with ins_right:
                    st.markdown(
                        f"""
                        <div class="inspector-box">
                            <h3 style="margin-top:0;">{s_row['student_id']} &nbsp;<span class="badge" style="background:{s_color}">{s_lvl}</span></h3>
                            <p style="color:#cbd5e1; margin-bottom:12px;">
                                <b>Section:</b> {s_row['section']} &nbsp;|&nbsp;
                                <b>Risk Probability:</b> {s_prob:.1%} &nbsp;|&nbsp;
                                <b>Study Hours/Wk:</b> {s_row['study_hours_wk']:.1f} &nbsp;|&nbsp;
                                <b>Late Submissions:</b> {int(s_row['late_submissions'])}
                            </p>
                            <p style="color:#94a3b8; font-weight:600; margin-bottom:8px;">Personalized Intervention Advice:</p>
                        """,
                        unsafe_allow_html=True,
                    )
                    for tip in get_advice(s_row):
                        st.markdown(f'<div class="advice-item">{tip}</div>', unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

        except ValueError as e:
            st.error(f"CSV validation error: {e}")
        except Exception as e:
            st.error(f"Could not process this CSV file: {e}")

# ================= TAB 2: SINGLE STUDENT SIMULATOR =================
with tab_single:
    st.subheader("🧪 What-If Risk Simulator (No Dataset Required)")
    st.caption("Adjust sliders to test how attendance, marks, study hours, and late submissions affect predicted risk.")
    left, right = st.columns(2)
    with left:
        attendance = st.slider("Attendance %", 0, 100, 80)
        quiz = st.slider("Quiz Average", 0, 100, 65)
        assignment = st.slider("Assignment %", 0, 100, 70)
        midterm = st.slider("Midterm Marks", 0, 100, 60)
    with right:
        lab = st.slider("Lab Marks", 0, 100, 70)
        hours = st.slider("Study Hours per Week", 0, 25, 8)
        late = st.number_input("Late Submissions", 0, 20, 2)

    sim_student = {
        "attendance_pct": attendance,
        "quiz_avg": quiz,
        "assignment_pct": assignment,
        "midterm_marks": midterm,
        "lab_marks": lab,
        "study_hours_wk": hours,
        "late_submissions": late,
    }
    sim_student["avg_score"] = (quiz + assignment + midterm + lab) / 4
    sim_student["low_attendance_flag"] = int(attendance < 75)
    sim_student["risk_indicators_count"] = (
        int(attendance < 75)
        + int(sim_student["avg_score"] < 50)
        + int(late >= 4)
        + int(hours < 5)
    )

    sim_prob = float(model.predict_proba(pd.DataFrame([sim_student])[features])[0, 1])
    sim_level = get_risk_level(sim_prob)
    sim_color = RISK_COLORS[sim_level]

    st.markdown(
        f"### Predicted Risk: {sim_prob:.1%} &nbsp;<span class='badge' style='background:{sim_color}'>{sim_level}</span>",
        unsafe_allow_html=True,
    )
    for tip in get_advice(sim_student):
        st.markdown(f'<div class="advice-item">{tip}</div>', unsafe_allow_html=True)

# ================= TAB 3: MODEL PERFORMANCE =================
with tab_model:
    st.subheader("🧠 Trained Model Comparison (5-Fold Cross-Validation)")
    st.dataframe(bundle["cv_table"], use_container_width=True, hide_index=True)
    st.info(
        "Accuracy alone can mislead when classes are imbalanced: a model that predicts 'Not at Risk' "
        "for everyone still gets high accuracy while catching zero struggling students. "
        "That is why model selection prioritizes **F1** and **Recall**."
    )

    st.subheader("🎚️ Threshold Sensitivity on Held-Out Evaluation Split")
    y_test = bundle["y_test"]
    preds = (bundle["test_probs"] >= active_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    cost = fn * bundle["fn_cost"] + fp * bundle["fp_cost"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Caught At-Risk (TP)", tp, "True Positives", "#10b981")
    with m2:
        kpi_card("Missed At-Risk (FN)", fn, "False Negatives", "#ef4444")
    with m3:
        kpi_card("Extra Warnings (FP)", fp, "False Positives", "#f59e0b")
    with m4:
        kpi_card(f"Total Cost (FN×{bundle['fn_cost']} + FP×{bundle['fp_cost']})", cost, "Lower is better", "#60a5fa")

    st.write(
        f"**Recall:** {recall_score(y_test, preds, zero_division=0):.2f} &nbsp;|&nbsp; "
        f"**Precision:** {precision_score(y_test, preds, zero_division=0):.2f}"
    )
