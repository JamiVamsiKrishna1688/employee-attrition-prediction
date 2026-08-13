import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="Dashboard",
    page_icon="🏠",
    layout="wide"
)


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "attrition_model.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "Palo Alto Networks.csv"
)


saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
preprocessor = saved_model["preprocessor"]
threshold = saved_model["threshold"]


df = pd.read_csv(DATA_PATH)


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

    if probability < 0.30:
        return "Low Risk"

    elif probability < threshold:
        return "Medium Risk"

    else:
        return "High Risk"


df["RiskCategory"] = df[
    "AttritionProbability"
].apply(assign_risk)


total_employees = len(df)

high_risk_count = (
    df["RiskCategory"] == "High Risk"
).sum()

medium_risk_count = (
    df["RiskCategory"] == "Medium Risk"
).sum()

low_risk_count = (
    df["RiskCategory"] == "Low Risk"
).sum()

average_risk = (
    df["AttritionProbability"].mean()
)

actual_attrition = (
    df["Attrition"] == 1
).sum()

actual_attrition_rate = (
    actual_attrition /
    total_employees
    if total_employees > 0
    else 0
)


st.title("🏠 Employee Attrition Dashboard")

st.markdown(
    "### AI-powered overview of employee attrition risk"
)

st.divider()


st.subheader("📊 Workforce Overview")


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "👥 Total Employees",
        total_employees
    )


with col2:

    st.metric(
        "📊 Average Predicted Risk",
        f"{average_risk:.2%}"
    )


with col3:

    st.metric(
        "🚨 High-Risk Employees",
        high_risk_count
    )


with col4:

    st.metric(
        "⚠️ Medium-Risk Employees",
        medium_risk_count
    )


st.divider()


st.subheader("🎯 Attrition Risk Overview")


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "🟢 Low Risk",
        low_risk_count
    )


with col2:

    st.metric(
        "🟡 Medium Risk",
        medium_risk_count
    )


with col3:

    st.metric(
        "🔴 High Risk",
        high_risk_count
    )


with col4:

    st.metric(
        "📈 Actual Attrition Rate",
        f"{actual_attrition_rate:.2%}"
    )


st.divider()


st.subheader("📊 Risk Distribution")


risk_distribution = pd.Series(
    {
        "Low Risk": low_risk_count,
        "Medium Risk": medium_risk_count,
        "High Risk": high_risk_count
    }
)


st.bar_chart(
    risk_distribution
)


st.divider()


st.subheader("🏢 Department Risk Overview")


department_risk = (
    df
    .groupby("Department")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)


st.bar_chart(
    department_risk
)


st.divider()


st.subheader("👔 Job Role Risk Overview")


job_role_risk = (
    df
    .groupby("JobRole")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)


st.bar_chart(
    job_role_risk
)


st.divider()


st.subheader("⏰ Overtime Risk")


overtime_risk = (
    df
    .groupby("OverTime")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
)


st.bar_chart(
    overtime_risk
)


st.divider()


st.subheader("🔥 Highest-Risk Employees")


top_risk = df.sort_values(
    "AttritionProbability",
    ascending=False
).head(10)


display_columns = [
    "AttritionProbability",
    "RiskCategory",
    "Age",
    "Department",
    "JobRole",
    "OverTime",
    "JobSatisfaction",
    "MonthlyIncome",
    "YearsAtCompany"
]


top_risk_display = top_risk[
    display_columns
].copy()


top_risk_display[
    "AttritionProbability"
] = (
    top_risk_display[
        "AttritionProbability"
    ]
    .map(lambda x: f"{x:.2%}")
)


top_risk_display = top_risk_display.rename(
    columns={
        "AttritionProbability":
            "Attrition Probability",
        "RiskCategory":
            "Risk Category",
        "JobRole":
            "Job Role",
        "OverTime":
            "OverTime",
        "JobSatisfaction":
            "Job Satisfaction",
        "MonthlyIncome":
            "Monthly Income",
        "YearsAtCompany":
            "Years At Company"
    }
)


st.dataframe(
    top_risk_display,
    use_container_width=True,
    hide_index=True
)


st.divider()


st.subheader("💡 Dashboard Insights")


highest_department = (
    department_risk.idxmax()
    if not department_risk.empty
    else "N/A"
)

highest_department_risk = (
    department_risk.max()
    if not department_risk.empty
    else 0
)


highest_job_role = (
    job_role_risk.idxmax()
    if not job_role_risk.empty
    else "N/A"
)

highest_job_role_risk = (
    job_role_risk.max()
    if not job_role_risk.empty
    else 0
)


overtime_yes_risk = overtime_risk.get(
    "Yes",
    0
)

overtime_no_risk = overtime_risk.get(
    "No",
    0
)


st.write(
    f"• **Highest-risk department:** "
    f"{highest_department} "
    f"({highest_department_risk:.2f}% average predicted risk)"
)


st.write(
    f"• **Highest-risk job role:** "
    f"{highest_job_role} "
    f"({highest_job_role_risk:.2f}% average predicted risk)"
)


if overtime_yes_risk > overtime_no_risk:

    st.write(
        f"• Employees working overtime have higher "
        f"average predicted risk "
        f"({overtime_yes_risk:.2f}%)."
    )

else:

    st.write(
        f"• Employees not working overtime have higher "
        f"average predicted risk "
        f"({overtime_no_risk:.2f}%)."
    )


st.write(
    f"• **{high_risk_count} employees** are currently "
    f"classified as high risk."
)


st.write(
    f"• **{medium_risk_count} employees** are currently "
    f"classified as medium risk."
)


st.write(
    f"• **{low_risk_count} employees** are currently "
    f"classified as low risk."
)


st.divider()


st.subheader("🤖 Model Information")


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Model",
        "Balanced Logistic Regression"
    )


with col2:

    st.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )


with col3:

    st.metric(
        "ROC-AUC",
        f"{saved_model['metrics']['roc_auc']:.4f}"
    )


st.info(
    f"""
    **Risk Classification**

    🟢 Low Risk: Below 30%

    🟡 Medium Risk: 30% to below {threshold:.0%}

    🔴 High Risk: {threshold:.0%} and above
    """
)


st.divider()


st.caption(
    f"Employee Attrition Prediction | "
    f"Balanced Logistic Regression | "
    f"Threshold: {threshold:.2f}"
)