import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="High Risk Employees",
    page_icon="🚨",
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


st.title("🚨 High-Risk Employees")

st.markdown(
    "### Employees with the highest predicted attrition risk"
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


high_risk_df = df[
    df["RiskCategory"] == "High Risk"
].copy()


high_risk_df = high_risk_df.sort_values(
    "AttritionProbability",
    ascending=False
)


total_high_risk = len(high_risk_df)


average_probability = (
    high_risk_df["AttritionProbability"].mean()
    if total_high_risk > 0
    else 0
)


st.subheader("📊 High-Risk Overview")


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "🔴 High-Risk Employees",
        total_high_risk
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


st.subheader("🔴 High-Risk Employee List")


if total_high_risk > 0:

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


    display_df = high_risk_df[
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


    st.subheader("🔥 Top 20 Highest-Risk Employees")


    top_20 = high_risk_df.head(20)[
        display_columns
    ].copy()


    top_20["AttritionProbability"] = (
        top_20["AttritionProbability"]
        .map(lambda x: f"{x:.2%}")
    )


    top_20 = top_20.rename(
        columns={
            "AttritionProbability":
                "Risk Probability",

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
        top_20,
        width="stretch",
        hide_index=True
    )


    st.divider()


    st.subheader("📥 Export High-Risk Employees")


    download_df = high_risk_df[
        display_columns
    ].copy()


    csv = download_df.to_csv(
        index=False
    )


    st.download_button(
        label="📥 Download High-Risk Employees",
        data=csv,
        file_name="high_risk_employees.csv",
        mime="text/csv",
        width="stretch"
    )


else:

    st.success(
        "🎉 No high-risk employees found."
    )


st.divider()


st.caption(
    f"Final model: Balanced Logistic Regression | "
    f"Decision Threshold: {threshold:.2f}"
)