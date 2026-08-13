import streamlit as st
import pandas as pd
import joblib
import os


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HR Recommendations",
    page_icon="📋",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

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


# ============================================================
# LOAD MODEL
# ============================================================

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
preprocessor = saved_model["preprocessor"]
threshold = saved_model["threshold"]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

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


# ============================================================
# PREDICTIONS FOR ALL EMPLOYEES
# ============================================================

X = df.drop(columns=["Attrition"])

X_processed = preprocessor.transform(X)

df["AttritionProbability"] = (
    model.predict_proba(X_processed)[:, 1]
)


# ============================================================
# RISK CLASSIFICATION
# ============================================================

def assign_risk(probability):

    if probability >= threshold:
        return "High Risk"

    elif probability >= 0.30:
        return "Medium Risk"

    else:
        return "Low Risk"


df["RiskCategory"] = df["AttritionProbability"].apply(
    assign_risk
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("📋 HR Recommendations")

st.markdown(
    "### AI-powered recommendations for employee retention"
)

st.divider()


# ============================================================
# EMPLOYEE SELECTION
# ============================================================

st.subheader("🔎 Select Employee")

employee_index = st.selectbox(
    "Select an employee",
    df.index,
    format_func=lambda x: (
        f"Employee {x + 1} | "
        f"{df.loc[x, 'Department']} | "
        f"{df.loc[x, 'JobRole']}"
    )
)


employee = df.loc[employee_index]

probability = employee["AttritionProbability"]

risk = employee["RiskCategory"]


# ============================================================
# RISK ASSESSMENT
# ============================================================

st.divider()

st.subheader("🎯 Employee Risk Assessment")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Attrition Probability",
        f"{probability:.2%}"
    )


with col2:

    st.metric(
        "Risk Category",
        risk
    )


with col3:

    st.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )


with col4:

    prediction = (
        "Likely to Leave"
        if probability >= threshold
        else "Likely to Stay"
    )

    st.metric(
        "Prediction",
        prediction
    )


# Risk message

if risk == "High Risk":

    st.error(
        "🚨 This employee requires immediate retention attention."
    )

elif risk == "Medium Risk":

    st.warning(
        "⚠️ This employee should be monitored and supported."
    )

else:

    st.success(
        "✅ This employee currently has a low attrition risk."
    )


st.progress(float(probability))

st.caption(
    f"Model decision threshold: {threshold:.2f}"
)


# ============================================================
# EMPLOYEE PROFILE
# ============================================================

st.divider()

st.subheader("👤 Employee Profile")

col1, col2, col3 = st.columns(3)


with col1:

    st.write(f"**Age:** {employee['Age']}")

    st.write(
        f"**Department:** {employee['Department']}"
    )

    st.write(
        f"**Job Role:** {employee['JobRole']}"
    )

    st.write(
        f"**Job Level:** {employee['JobLevel']}"
    )


with col2:

    st.write(
        f"**Monthly Income:** ₹{employee['MonthlyIncome']}"
    )

    st.write(
        f"**Years At Company:** "
        f"{employee['YearsAtCompany']}"
    )

    st.write(
        f"**Total Working Years:** "
        f"{employee['TotalWorkingYears']}"
    )

    st.write(
        f"**Years In Current Role:** "
        f"{employee['YearsInCurrentRole']}"
    )


with col3:

    st.write(
        f"**Overtime:** {employee['OverTime']}"
    )

    st.write(
        f"**Job Satisfaction:** "
        f"{employee['JobSatisfaction']}/4"
    )

    st.write(
        f"**Work-Life Balance:** "
        f"{employee['WorkLifeBalance']}/4"
    )

    st.write(
        f"**Years Since Last Promotion:** "
        f"{employee['YearsSinceLastPromotion']}"
    )


# ============================================================
# HR RECOMMENDATIONS
# ============================================================

st.divider()

st.subheader("💡 HR Recommendations")

recommendations = []


# ------------------------------------------------------------
# Risk-based recommendation
# ------------------------------------------------------------

if risk == "High Risk":

    recommendations.append(
        (
            "🚨 Immediate Retention Discussion",
            "Schedule a one-on-one discussion with the employee "
            "to understand their concerns, career expectations, "
            "and potential reasons for leaving."
        )
    )

    recommendations.append(
        (
            "📋 Create a Retention Plan",
            "Develop a personalized retention plan based on "
            "the employee's workload, compensation, satisfaction, "
            "and career development needs."
        )
    )


elif risk == "Medium Risk":

    recommendations.append(
        (
            "⚠️ Regular Employee Check-in",
            "Schedule periodic check-ins to identify concerns "
            "before they become serious retention issues."
        )
    )

    recommendations.append(
        (
            "📊 Monitor Employee Engagement",
            "Monitor workload, satisfaction, career development "
            "and workplace engagement over time."
        )
    )


else:

    recommendations.append(
        (
            "✅ Maintain Employee Engagement",
            "Continue existing engagement and development "
            "initiatives to maintain employee satisfaction."
        )
    )


# ------------------------------------------------------------
# Overtime
# ------------------------------------------------------------

if employee["OverTime"] == "Yes":

    recommendations.append(
        (
            "⏰ Review Workload",
            "The employee works overtime. Review workload, "
            "working hours and resource allocation."
        )
    )


# ------------------------------------------------------------
# Work-life balance
# ------------------------------------------------------------

if employee["WorkLifeBalance"] <= 2:

    recommendations.append(
        (
            "⚖️ Improve Work-Life Balance",
            "Consider flexible working arrangements, "
            "workload adjustments and better scheduling."
        )
    )


# ------------------------------------------------------------
# Job satisfaction
# ------------------------------------------------------------

if employee["JobSatisfaction"] <= 2:

    recommendations.append(
        (
            "😊 Improve Job Satisfaction",
            "Discuss workplace concerns, job expectations "
            "and possible improvements with the employee."
        )
    )


# ------------------------------------------------------------
# Environment satisfaction
# ------------------------------------------------------------

if employee["EnvironmentSatisfaction"] <= 2:

    recommendations.append(
        (
            "🏢 Review Work Environment",
            "Identify workplace, team or organizational issues "
            "that may be affecting employee satisfaction."
        )
    )


# ------------------------------------------------------------
# Relationship satisfaction
# ------------------------------------------------------------

if employee["RelationshipSatisfaction"] <= 2:

    recommendations.append(
        (
            "🤝 Improve Workplace Relationships",
            "Evaluate team dynamics and manager-employee "
            "relationships and address potential conflicts."
        )
    )


# ------------------------------------------------------------
# Promotion delay
# ------------------------------------------------------------

if employee["YearsSinceLastPromotion"] >= 3:

    recommendations.append(
        (
            "📈 Career Growth Discussion",
            "Discuss career progression, promotion opportunities "
            "and skill development."
        )
    )


# ------------------------------------------------------------
# Compensation
# ------------------------------------------------------------

income_median = df["MonthlyIncome"].median()

if employee["MonthlyIncome"] < income_median:

    recommendations.append(
        (
            "💰 Compensation Review",
            "The employee's income is below the dataset median. "
            "Consider reviewing compensation, benefits and "
            "career progression."
        )
    )


# ------------------------------------------------------------
# Job involvement
# ------------------------------------------------------------

if employee["JobInvolvement"] <= 2:

    recommendations.append(
        (
            "🎯 Increase Job Involvement",
            "Provide meaningful responsibilities and opportunities "
            "for the employee to participate in important projects."
        )
    )


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

if employee["TrainingTimesLastYear"] <= 2:

    recommendations.append(
        (
            "📚 Provide Learning Opportunities",
            "Consider additional training, certifications "
            "or professional development programs."
        )
    )


# ============================================================
# DISPLAY RECOMMENDATIONS
# ============================================================

for title, description in recommendations:

    with st.container(border=True):

        st.markdown(f"### {title}")

        st.write(description)


# ============================================================
# RISK FACTORS
# ============================================================

st.divider()

st.subheader("📊 Employee Risk Factors")

risk_factors = []


if employee["OverTime"] == "Yes":

    risk_factors.append("Overtime")


if employee["WorkLifeBalance"] <= 2:

    risk_factors.append("Poor Work-Life Balance")


if employee["JobSatisfaction"] <= 2:

    risk_factors.append("Low Job Satisfaction")


if employee["EnvironmentSatisfaction"] <= 2:

    risk_factors.append(
        "Low Environment Satisfaction"
    )


if employee["RelationshipSatisfaction"] <= 2:

    risk_factors.append(
        "Low Relationship Satisfaction"
    )


if employee["YearsSinceLastPromotion"] >= 3:

    risk_factors.append("Promotion Delay")


if employee["MonthlyIncome"] < income_median:

    risk_factors.append("Below-Median Income")


if employee["JobInvolvement"] <= 2:

    risk_factors.append("Low Job Involvement")


if employee["TrainingTimesLastYear"] <= 2:

    risk_factors.append("Low Training Frequency")


if risk_factors:

    for factor in risk_factors:

        st.warning(
            f"⚠️ {factor}"
        )

else:

    st.success(
        "✅ No major predefined risk factors were identified."
    )


# ============================================================
# HR ACTION PLAN
# ============================================================

st.divider()

st.subheader("📋 Recommended HR Action Plan")


if risk == "High Risk":

    st.error(
        """
        **Priority: HIGH**

        1. Conduct an immediate retention discussion.
        2. Identify the employee's main concerns.
        3. Review workload and overtime.
        4. Discuss compensation and career growth.
        5. Create a personalized retention plan.
        6. Reassess the employee's risk periodically.
        """
    )


elif risk == "Medium Risk":

    st.warning(
        """
        **Priority: MEDIUM**

        1. Schedule regular employee check-ins.
        2. Monitor satisfaction and workload.
        3. Discuss career development opportunities.
        4. Address identified workplace concerns.
        5. Monitor changes in attrition probability.
        """
    )


else:

    st.success(
        """
        **Priority: LOW**

        1. Maintain current employee engagement.
        2. Continue professional development opportunities.
        3. Recognize employee contributions.
        4. Monitor satisfaction periodically.
        5. Maintain a positive work environment.
        """
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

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
        "ROC-AUC",
        "0.8038"
    )


with col3:

    st.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )


st.caption(
    "Employee Attrition Prediction | "
    "HR Recommendation System | "
    f"Balanced Logistic Regression | "
    f"Threshold: {threshold:.2f}"
)