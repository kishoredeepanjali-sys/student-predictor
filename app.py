import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.express as px

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "student_performance.csv"
FEATURES = ["attendance", "study_hours", "previous_marks", "assignment_score", "backlogs"]
TARGET = "performance_score"

@st.cache_resource
def train_model():
    data = pd.read_csv(DATA_PATH)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=180, max_depth=10, min_samples_leaf=3, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, mean_absolute_error(y_test, predictions), r2_score(y_test, predictions), data

model, mae, r2, dataset = train_model()

st.title("🎓 Student Performance & Academic Risk Predictor")
st.caption("An offline Machine Learning mini project | Random Forest Regression")
st.info(
    "Enter a student's academic details to estimate their performance and identify "
    "whether they may need extra academic support. This is an educational decision-support demo, "
    "not an official result or a guarantee."
)

with st.sidebar:
    st.header("📘 About the project")
    st.write("This app uses a Random Forest Regression model trained on an illustrative academic dataset.")
    st.write("Inputs: attendance, daily study hours, previous marks, assignment score and backlogs.")
    st.divider()
    st.metric("Training records", f"{len(dataset):,}")
    st.metric("Test MAE", f"{mae:.2f} marks")
    st.metric("Test R²", f"{r2:.2f}")
    st.caption("Metrics are measured on a held-out split of the included demo dataset.")

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("🧑‍🎓 Student details")
    name = st.text_input("Student name (optional)", placeholder="Enter student name")
    c1, c2 = st.columns(2)
    with c1:
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
        previous_marks = st.slider("Previous exam marks (%)", 0, 100, 65)
    with c2:
        assignment_score = st.slider("Assignment score (%)", 0, 100, 70)
        backlogs = st.number_input("Current backlogs", min_value=0, max_value=20, value=0, step=1)
    predict = st.button("🔍 Predict performance", type="primary", use_container_width=True)

with right:
    st.subheader("📊 Prediction")
    if predict:
        input_df = pd.DataFrame([{
            "attendance": attendance,
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "backlogs": backlogs
        }])
        score = float(np.clip(model.predict(input_df)[0], 0, 100))
        if score >= 70:
            risk, advice, badge = "Low", "Maintain the current routine and keep revising regularly.", "🟢"
        elif score >= 50:
            risk, advice, badge = "Moderate", "Create a weekly study timetable and improve weaker subjects.", "🟠"
        else:
            risk, advice, badge = "High", "Arrange academic support, attend classes regularly and set short daily study targets.", "🔴"

        st.success(f"Prediction generated{f' for {name}' if name.strip() else ''}.")
        m1, m2 = st.columns(2)
        m1.metric("Estimated performance", f"{score:.1f}/100")
        m2.metric("Academic risk category", f"{badge} {risk}")
        st.progress(int(score))
        st.write("**Suggested next step:**", advice)
        st.caption("Risk bands are simple project rules based on the estimated score; they are not a clinical or institutional assessment.")
    else:
        st.markdown(
            "<div style='padding:28px;border:1px dashed #9aa4b2;border-radius:12px;text-align:center;'>"
            "<h3>Ready to predict</h3><p>Enter student details and click the button.</p></div>",
            unsafe_allow_html=True
        )

st.divider()
tab1, tab2, tab3 = st.tabs(["📈 Dataset overview", "🧠 Model insights", "ℹ️ How it works"])

with tab1:
    a, b, c = st.columns(3)
    a.metric("Average performance", f"{dataset[TARGET].mean():.1f}%")
    b.metric("Average attendance", f"{dataset['attendance'].mean():.1f}%")
    c.metric("Average study time", f"{dataset['study_hours'].mean():.1f} hrs/day")
    fig = px.histogram(dataset, x=TARGET, nbins=25, title="Distribution of demo performance scores")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The bundled dataset is synthetic and generated for demonstration. Replace it with consented, anonymised real student data before making real institutional decisions.")

with tab2:
    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)
    fig2 = px.bar(importance, x="Importance", y="Feature", orientation="h",
                  title="Random Forest feature importance")
    st.plotly_chart(fig2, use_container_width=True)
    st.write("Feature importance indicates how much a feature contributed to the model's tree splits. It does not prove cause and effect.")

with tab3:
    st.markdown("""
    **Workflow**
    1. Load the CSV dataset using Pandas.
    2. Separate input features and target performance score.
    3. Split records into training and testing sets.
    4. Train a Random Forest Regressor.
    5. Evaluate it using MAE and R².
    6. Predict a score from the values entered in the interface.
    7. Convert the score into a simple academic-support category.

    **Why Random Forest?** It combines many decision trees and can model non-linear patterns without requiring feature scaling.
    """)
    st.code("RandomForestRegressor(n_estimators=180, max_depth=10, random_state=42)", language="python")

st.divider()
st.caption("Mini Project | Python • Pandas • Scikit-learn • Streamlit • Plotly")
