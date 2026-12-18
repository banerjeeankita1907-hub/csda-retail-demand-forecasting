from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

FEATURES = ["attendance_pct", "study_hours_per_week", "assignment_avg_pct", "quiz_avg_pct", "previous_gpa_10", "lms_activity_score_10"]
LABELS = {
    "attendance_pct": "Attendance (%)",
    "study_hours_per_week": "Study hours per week",
    "assignment_avg_pct": "Assignment average (%)",
    "quiz_avg_pct": "Quiz average (%)",
    "previous_gpa_10": "Previous GPA (out of 10)",
    "lms_activity_score_10": "LMS activity score (out of 10)",
}

st.set_page_config(page_title="EarlyTrack | Academic Early Warning", page_icon="🎓", layout="wide")
st.markdown("""
<style>
.stApp {background:#f6f8fc}
.block-container {max-width:1180px;padding-top:2rem;padding-bottom:3rem}
.hero {background:linear-gradient(115deg,#14213d,#274c77);padding:1.5rem 1.7rem;border-radius:18px;color:white;margin-bottom:1rem}
.hero h1 {font-size:2.3rem;color:white;margin:0}
.hero p {color:#e7effa;margin:.25rem 0 0 0}
.warning {background:#fff4d6;border-left:5px solid #d69b39;padding:1rem;border-radius:9px;margin:1rem 0;color:#493711}
div[data-testid="stMetric"] {background:white;border:1px solid #e6eaf0;padding:1rem;border-radius:12px}
</style>
<div class="hero"><h1>🎓 EarlyTrack</h1><p>Student Academic Risk Prediction & Early-Warning System</p></div>
<div class="warning"><b>Research prototype — synthetic data only.</b> The model is trained on generated demonstration records, not actual student records. It has not been validated on real students. Its score is uncalibrated and is <b>not</b> a probability of failure. Use only for educational demonstration and human-led discussion; never for grading, ranking, admissions, scholarships, discipline, or other consequential decisions.</div>
""", unsafe_allow_html=True)

@st.cache_resource
def train_demo_models():
    rng = np.random.default_rng(42)
    n = 1500
    attendance = np.clip(rng.normal(79, 12, n), 35, 100)
    study = np.clip(rng.gamma(2.3, 2.4, n), .2, 25)
    assignment = np.clip(.42*attendance + .9*study + rng.normal(28, 11, n), 0, 100)
    quiz = np.clip(.36*attendance + 1.5*study + .23*assignment + rng.normal(8, 12, n), 0, 100)
    gpa = np.clip(.035*attendance + .018*assignment + .016*quiz + rng.normal(3.1, .9, n), 0, 10)
    lms = np.clip(1.8 + .075*study + .025*assignment + rng.normal(0, 1.3, n), 0, 10)
    signal = (.055*(70-attendance) + .045*(65-assignment) + .040*(60-quiz)
              + .60*(6.5-gpa) + .17*(5-study) + .10*(4-lms) + rng.normal(0, 1.8, n))
    probability = 1/(1+np.exp(-signal))
    risk = (rng.random(n) < probability).astype(int)
    data = pd.DataFrame({
        "attendance_pct": np.round(attendance, 1),
        "study_hours_per_week": np.round(study, 1),
        "assignment_avg_pct": np.round(assignment, 1),
        "quiz_avg_pct": np.round(quiz, 1),
        "previous_gpa_10": np.round(gpa, 2),
        "lms_activity_score_10": np.round(lms, 2),
        "at_risk": risk,
    })
    X, y = data[FEATURES], data["at_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = model.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, score),
            "Confusion matrix": confusion_matrix(y_test, pred),
        }
    best = max(metrics, key=lambda name: metrics[name]["F1-score"])
    return data, models, metrics, best, len(X_train), len(X_test)

with st.spinner("Preparing the synthetic demonstration and fitting the models…"):
    data, models, metrics, best_name, train_count, test_count = train_demo_models()
model = models["Logistic Regression"]

with st.sidebar:
    st.title("EarlyTrack")
    st.caption("CSDA Capstone II demonstration")
    st.markdown("**Dataset**")
    st.write("1,500 generated records")
    st.write(f"{train_count:,} training · {test_count:,} test")
    st.write("6 learning indicators")
    st.markdown("---")
    st.caption("No name, roll number, email, or other personal identifier is requested.")

tab1, tab2, tab3 = st.tabs(["Individual demo", "Batch CSV demo", "Model evaluation"])

with tab1:
    st.subheader("Assess a fictional learning profile")
    st.write("Enter illustrative values only. Avoid personal or identifiable data.")
    with st.form("profile_form"):
        a, b, c = st.columns(3)
        with a:
            attendance = st.slider("Attendance (%)", 0, 100, 78)
            study = st.slider("Study hours per week", 0.0, 30.0, 8.0, .5)
        with b:
            assignment = st.slider("Assignment average (%)", 0, 100, 70)
            quiz = st.slider("Quiz average (%)", 0, 100, 65)
        with c:
            gpa = st.slider("Previous GPA (out of 10)", 0.0, 10.0, 7.0, .1)
            lms = st.slider("LMS activity (out of 10)", 0.0, 10.0, 5.0, .1)
        submitted = st.form_submit_button("Analyse fictional profile", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([{
            "attendance_pct": attendance,
            "study_hours_per_week": study,
            "assignment_avg_pct": assignment,
            "quiz_avg_pct": quiz,
            "previous_gpa_10": gpa,
            "lms_activity_score_10": lms,
        }], columns=FEATURES)
        flagged = int(model.predict(row)[0])
        raw_score = float(model.predict_proba(row)[0, 1])
        left, right = st.columns([1, 2])
        with left:
            st.metric("Uncalibrated model score", f"{raw_score:.1%}")
            st.caption("Not a calibrated probability of failure.")
        with right:
            if flagged:
                st.warning("Prototype flag: a human review may be worth considering.")
            else:
                st.success("Prototype flag: this sample was not flagged by the model.")
            st.write("**Possible human follow-up:** discuss learning barriers, review course-specific assessment patterns, and offer appropriate support. Do not act on this output alone.")
        st.caption("This is a synthetic-data classroom demonstration, not an assessment of a real person's academic prospects.")

with tab2:
    st.subheader("Batch CSV assessment")
    st.write("Required columns: " + ", ".join(FEATURES))
    st.info("Use fictional demonstration data only. Do not upload identifiable or sensitive student records.")
    sample = data[FEATURES].head(10)
    st.download_button("Download 10-row sample CSV", sample.to_csv(index=False).encode("utf-8"), "earlytrack_sample_profiles.csv", "text/csv")
    upload = st.file_uploader("Upload a CSV", type=["csv"])
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            missing = [column for column in FEATURES if column not in frame.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                numeric = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
                if numeric.isna().any().any():
                    st.error("Required columns contain blank or non-numeric values.")
                elif ((numeric["attendance_pct"] < 0) | (numeric["attendance_pct"] > 100)).any() or ((numeric["assignment_avg_pct"] < 0) | (numeric["assignment_avg_pct"] > 100)).any() or ((numeric["quiz_avg_pct"] < 0) | (numeric["quiz_avg_pct"] > 100)).any() or ((numeric["previous_gpa_10"] < 0) | (numeric["previous_gpa_10"] > 10)).any() or ((numeric["lms_activity_score_10"] < 0) | (numeric["lms_activity_score_10"] > 10)).any() or (numeric["study_hours_per_week"] < 0).any():
                    st.error("Values are outside expected ranges. Check percentage values (0–100), GPA/LMS scores (0–10), and non-negative study hours.")
                else:
                    predictions = model.predict(numeric[FEATURES]).astype(int)
                    scores = model.predict_proba(numeric[FEATURES])[:, 1]
                    result = frame.copy()
                    result["prototype_flag"] = np.where(predictions == 1, "Human review may be worth considering", "Not flagged by prototype")
                    result["uncalibrated_model_score"] = np.round(scores, 4)
                    x, y, z = st.columns(3)
                    x.metric("Rows analysed", len(result))
                    y.metric("Flagged by prototype", int((predictions == 1).sum()))
                    z.metric("Not flagged", int((predictions == 0).sum()))
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    st.download_button("Download prediction results", result.to_csv(index=False).encode("utf-8"), "earlytrack_demo_results.csv", "text/csv", type="primary")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

with tab3:
    st.subheader("Evaluation on the synthetic hold-out set")
    st.caption("Generated data only; these metrics are not evidence of performance on real students.")
    lr = metrics["Logistic Regression"]
    rf = metrics["Random Forest"]
    cols = st.columns(5)
    for col, metric_name in zip(cols, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
        col.metric(metric_name, f"{lr[metric_name]:.1%}")
    comparison = pd.DataFrame({name: {key: value for key, value in values.items() if key != "Confusion matrix"} for name, values in metrics.items()}).T
    st.markdown("**Model comparison**")
    st.dataframe(comparison.style.format("{:.1%}"), use_container_width=True)
    st.bar_chart(comparison.T)
    st.markdown(f"**Selected model:** {best_name} (highest F1-score in this synthetic experiment).")
    cm = lr["Confusion matrix"]
    cm_frame = pd.DataFrame(cm, index=["Actual not at-risk", "Actual at-risk"], columns=["Predicted not at-risk", "Predicted at-risk"])
    st.markdown("**Logistic Regression confusion matrix**")
    st.dataframe(cm_frame, use_container_width=True)
    st.markdown("**Synthetic data distribution**")
    st.bar_chart(data["at_risk"].value_counts().rename(index={0: "Not at-risk", 1: "At-risk"}))
    st.download_button("Download synthetic dataset (1,500 rows)", data.to_csv(index=False).encode("utf-8"), "earlytrack_synthetic_dataset.csv", "text/csv")

st.divider()
st.caption("EarlyTrack · CSDA Capstone II prototype · Generated synthetic data only · Human oversight required")
