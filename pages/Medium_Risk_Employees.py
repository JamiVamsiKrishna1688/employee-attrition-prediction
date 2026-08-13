import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="Medium Risk Employees",
    page_icon="🟡",
    layout="wide"
)


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "attrition_model.pkl"
)

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "raw",
    "Palo Alto Networks.csv"
)


saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
preprocessor = saved_model["preprocessor"]
threshold = saved_model["threshold"]


df = pd.read_csv(DATA_PATH)


st.title("🟡 Medium-Risk Employees")

st.markdown(
    "### Employees with medium predicted attrition risk"
)

st.divider()


st.subheader("⚙️ Risk Analysis")


df["IncomeExperienceRatio"] = (
    df["MonthlyIncome"] /
    (df["TotalWorkingYears"] + 1)
)

df["PromotionDelay"] = (
    df["YearsSinceLastPromotion"] >
    df["YearsInCurrentRole"]
).astype(int)

df["EngagementScore"] = (
    df["JobInvolvement"] +
    df["JobSatisfaction"] +
    df["EnvironmentSatisfaction"] +
    df["RelationshipSatisfaction"] +
    df["WorkLifeBalance"]
)

df["WorkloadStress"] = (
    (df["OverTime"] == "Yes") &
    (df["WorkLifeBalance"] <= 2)
).astype(int)


X = df.drop(
    columns=["Attrition"]
)


X_processed = preprocessor.transform(X)


probabilities = model.predict_proba(
    X_processed
)[:, 1]


df["AttritionProbability"] = probabilities


def assign_risk(probability):

    if probability >= threshold:
        return "High Risk"

    elif probability >= 0.30:
        return "Medium Risk"

    else:
        return "Low Risk"


df["RiskCategory"] = df[
    "AttritionProbability"
].apply(assign_risk)


medium_risk_df = df[
    df["RiskCategory"] == "Medium Risk"
].copy()


medium_risk_df = medium_risk_df.sort_values(
    "AttritionProbability",
    ascending=False
)


total_medium_risk = len(medium_risk_df)


average_probability = (
    medium_risk_df["AttritionProbability"].mean()
    if total_medium_risk > 0
    else 0
)


st.subheader("📊 Medium-Risk Overview")


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "🟡 Medium-Risk Employees",
        total_medium_risk
    )


with col2:

    st.metric(
        "Average Risk",
        f"{average_probability:.2%}"
    )


with col3:

    st.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )


st.divider()


st.subheader("🟡 Medium-Risk Employee List")


if total_medium_risk > 0:

    display_columns = [
        "AttritionProbability",
        "Age",
        "Department",
        "JobRole",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "OverTime",
        "MonthlyIncome",
        "YearsAtCompany"
    ]


    display_df = medium_risk_df[
        display_columns
    ].copy()


    display_df["AttritionProbability"] = (
        display_df["AttritionProbability"]
        .map(lambda x: f"{x:.2%}")
    )


    display_df = display_df.rename(
        columns={
            "AttritionProbability":
                "Attrition Probability",

            "JobRole":
                "Job Role",

            "JobSatisfaction":
                "Job Satisfaction",

            "EnvironmentSatisfaction":
                "Environment Satisfaction",

            "MonthlyIncome":
                "Monthly Income",

            "YearsAtCompany":
                "Years At Company"
        }
    )


    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )


    st.divider()


    st.subheader("📥 Export Medium-Risk Employees")


    download_df = medium_risk_df[
        display_columns
    ].copy()


    csv = download_df.to_csv(
        index=False
    )


    st.download_button(
        label="📥 Download Medium-Risk Employees",
        data=csv,
        file_name="medium_risk_employees.csv",
        mime="text/csv",
        width="stretch"
    )


else:

    st.success(
        "🎉 No medium-risk employees found."
    )


st.divider()


st.caption(
    f"Final model: Balanced Logistic Regression | "
    f"Decision Threshold: {threshold:.2f}"
)