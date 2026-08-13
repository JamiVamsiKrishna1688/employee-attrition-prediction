import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="Analytics",
    page_icon="📈",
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


X = df.drop(columns=["Attrition"])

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


st.title("📈 Employee Attrition Analytics")

st.markdown(
    "### Explore the factors associated with employee attrition risk"
)

st.divider()


st.subheader("🔎 Analytics Filters")


departments = [
    "All Departments"
] + sorted(
    df["Department"].dropna().unique().tolist()
)


selected_department = st.selectbox(
    "Select Department",
    departments
)


if selected_department != "All Departments":

    filtered_df = df[
        df["Department"] == selected_department
    ].copy()

else:

    filtered_df = df.copy()


st.divider()


total = len(filtered_df)


average_probability = (
    filtered_df["AttritionProbability"].mean()
    if total > 0
    else 0
)


high_risk_count = (
    filtered_df["RiskCategory"] == "High Risk"
).sum()


medium_risk_count = (
    filtered_df["RiskCategory"] == "Medium Risk"
).sum()


low_risk_count = (
    filtered_df["RiskCategory"] == "Low Risk"
).sum()


overtime_count = (
    filtered_df["OverTime"] == "Yes"
).sum()


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "👥 Employees",
        total
    )


with col2:

    st.metric(
        "📊 Average Risk",
        f"{average_probability:.2%}"
    )


with col3:

    st.metric(
        "🔴 High-Risk Employees",
        high_risk_count
    )


with col4:

    st.metric(
        "⏰ Overtime Employees",
        overtime_count
    )


st.divider()


st.subheader("🏢 Average Attrition Risk by Department")


department_analysis = (
    filtered_df
    .groupby("Department")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)


if not department_analysis.empty:

    st.bar_chart(
        department_analysis
    )

else:

    st.info(
        "No department data available."
    )


st.divider()


st.subheader("⏰ Attrition Risk by Overtime")


overtime_analysis = (
    filtered_df
    .groupby("OverTime")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
)


if not overtime_analysis.empty:

    st.bar_chart(
        overtime_analysis
    )

else:

    st.info(
        "No overtime data available."
    )


st.divider()


st.subheader("👔 Average Attrition Risk by Job Role")


job_role_analysis = (
    filtered_df
    .groupby("JobRole")["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)


if not job_role_analysis.empty:

    st.bar_chart(
        job_role_analysis
    )

else:

    st.info(
        "No job role data available."
    )


st.divider()


st.subheader("🎂 Attrition Risk by Age Group")


def age_group(age):

    if age < 25:
        return "Under 25"

    elif age < 35:
        return "25-34"

    elif age < 45:
        return "35-44"

    elif age < 55:
        return "45-54"

    else:
        return "55+"


filtered_df["AgeGroup"] = filtered_df[
    "Age"
].apply(age_group)


age_order = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55+"
]


age_analysis = (
    filtered_df
    .groupby("AgeGroup")["AttritionProbability"]
    .mean()
    .reindex(age_order)
    .mul(100)
    .round(2)
)


if not age_analysis.dropna().empty:

    st.bar_chart(
        age_analysis
    )

else:

    st.info(
        "No age-group data available."
    )


st.divider()


st.subheader("💰 Attrition Risk by Monthly Income")


filtered_df["IncomeGroup"] = pd.cut(
    filtered_df["MonthlyIncome"],
    bins=[
        0,
        3000,
        6000,
        10000,
        float("inf")
    ],
    labels=[
        "Below 3K",
        "3K - 6K",
        "6K - 10K",
        "Above 10K"
    ]
)


income_analysis = (
    filtered_df
    .groupby(
        "IncomeGroup",
        observed=True
    )["AttritionProbability"]
    .mean()
    .mul(100)
    .round(2)
)


if not income_analysis.empty:

    st.bar_chart(
        income_analysis
    )

else:

    st.info(
        "No income-group data available."
    )


st.divider()


st.subheader("📊 Risk Category Distribution")


risk_distribution = (
    filtered_df["RiskCategory"]
    .value_counts()
    .reindex(
        [
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ],
        fill_value=0
    )
)


st.bar_chart(
    risk_distribution
)


st.divider()


st.subheader("📋 Risk Category Summary")


risk_summary = pd.DataFrame({
    "Risk Category": [
        "High Risk",
        "Medium Risk",
        "Low Risk"
    ],

    "Employees": [
        high_risk_count,
        medium_risk_count,
        low_risk_count
    ]
})


if total > 0:

    risk_summary["Percentage"] = (
        risk_summary["Employees"] /
        total *
        100
    ).round(2)

else:

    risk_summary["Percentage"] = 0


st.dataframe(
    risk_summary,
    use_container_width=True,
    hide_index=True
)


st.divider()


st.subheader("💡 Key Insights")


if len(filtered_df) > 0:

    highest_department = (
        department_analysis.idxmax()
        if not department_analysis.empty
        else "N/A"
    )

    highest_department_risk = (
        department_analysis.max()
        if not department_analysis.empty
        else 0
    )


    highest_job_role = (
        job_role_analysis.idxmax()
        if not job_role_analysis.empty
        else "N/A"
    )

    highest_job_role_risk = (
        job_role_analysis.max()
        if not job_role_analysis.empty
        else 0
    )


    overtime_risk = overtime_analysis.get(
        "Yes",
        0
    )

    non_overtime_risk = overtime_analysis.get(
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


    if overtime_risk > non_overtime_risk:

        st.write(
            f"• Employees working overtime show higher "
            f"average predicted risk "
            f"({overtime_risk:.2f}%) compared with "
            f"employees not working overtime "
            f"({non_overtime_risk:.2f}%)."
        )

    elif non_overtime_risk > overtime_risk:

        st.write(
            f"• Employees not working overtime show higher "
            f"average predicted risk "
            f"({non_overtime_risk:.2f}%) compared with "
            f"employees working overtime "
            f"({overtime_risk:.2f}%)."
        )

    else:

        st.write(
            "• Overtime and non-overtime employees have "
            "the same average predicted risk."
        )


    st.write(
        f"• **{high_risk_count} employees** are classified "
        f"as high risk in the selected group."
    )


    st.write(
        f"• **{medium_risk_count} employees** are classified "
        f"as medium risk in the selected group."
    )


    st.write(
        f"• **{low_risk_count} employees** are classified "
        f"as low risk in the selected group."
    )


else:

    st.info(
        "No employees found for the selected department."
    )


st.divider()


st.subheader("⚙️ Model Information")


col1, col2 = st.columns(2)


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


st.info(
    f"""
    Risk categories are based on the model's predicted
    attrition probability.

    **Low Risk:** Below 30%

    **Medium Risk:** 30% to below {threshold:.0%}

    **High Risk:** {threshold:.0%} and above
    """
)


st.divider()


st.caption(
    f"Final model: Balanced Logistic Regression | "
    f"Decision Threshold: {threshold:.2f}"
)