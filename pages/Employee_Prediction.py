import streamlit as st
import pandas as pd
import os
import joblib


st.set_page_config(
    page_title="Employee Prediction",
    page_icon="🔍",
    layout="wide"
)


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "attrition_model.pkl"
)

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
preprocessor = saved_model["preprocessor"]
threshold = saved_model["threshold"]


st.title("🔍 Employee Attrition Prediction")
st.markdown("### Predict the attrition risk of an employee")

st.divider()


st.subheader("👤 Employee Information")

col1, col2, col3 = st.columns(3)


with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=70,
        value=30
    )

    business_travel = st.selectbox(
        "Business Travel",
        [
            "Non-Travel",
            "Travel_Rarely",
            "Travel_Frequently"
        ]
    )

    department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

    job_role = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources"
        ]
    )


with col2:

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=50000,
        value=5000
    )

    overtime = st.selectbox(
        "OverTime",
        ["No", "Yes"]
    )

    job_satisfaction = st.slider(
        "Job Satisfaction",
        1,
        4,
        3
    )

    environment_satisfaction = st.slider(
        "Environment Satisfaction",
        1,
        4,
        3
    )


with col3:

    total_working_years = st.number_input(
        "Total Working Years",
        min_value=0,
        max_value=50,
        value=5
    )

    years_at_company = st.number_input(
        "Years At Company",
        min_value=0,
        max_value=50,
        value=3
    )

    years_in_current_role = st.number_input(
        "Years In Current Role",
        min_value=0,
        max_value=20,
        value=2
    )

    years_since_last_promotion = st.number_input(
        "Years Since Last Promotion",
        min_value=0,
        max_value=20,
        value=1
    )


st.divider()


st.subheader("📊 Additional Information")

col1, col2, col3 = st.columns(3)


with col1:

    job_involvement = st.slider(
        "Job Involvement",
        1,
        4,
        3
    )

    relationship_satisfaction = st.slider(
        "Relationship Satisfaction",
        1,
        4,
        3
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    education_field = st.selectbox(
        "Education Field",
        [
            "Life Sciences",
            "Medical",
            "Marketing",
            "Technical Degree",
            "Human Resources",
            "Other"
        ]
    )


with col2:

    work_life_balance = st.slider(
        "Work Life Balance",
        1,
        4,
        3
    )

    num_companies_worked = st.number_input(
        "Number of Companies Worked",
        min_value=0,
        max_value=20,
        value=2
    )

    distance_from_home = st.number_input(
        "Distance From Home",
        min_value=1,
        max_value=30,
        value=5
    )

    years_with_curr_manager = st.number_input(
        "Years With Current Manager",
        min_value=0,
        max_value=20,
        value=2
    )


with col3:

    job_level = st.number_input(
        "Job Level",
        min_value=1,
        max_value=5,
        value=2
    )

    marital_status = st.selectbox(
        "Marital Status",
        [
            "Single",
            "Married",
            "Divorced"
        ]
    )

    education = st.number_input(
        "Education Level",
        min_value=1,
        max_value=5,
        value=3
    )

    stock_option_level = st.number_input(
        "Stock Option Level",
        min_value=0,
        max_value=3,
        value=1
    )


st.divider()


st.subheader("💼 Compensation & Performance")

col1, col2, col3 = st.columns(3)


with col1:

    monthly_rate = st.number_input(
        "Monthly Rate",
        min_value=0,
        max_value=30000,
        value=14000
    )

    hourly_rate = st.number_input(
        "Hourly Rate",
        min_value=0,
        max_value=150,
        value=65
    )

    daily_rate = st.number_input(
        "Daily Rate",
        min_value=0,
        max_value=1500,
        value=800
    )


with col2:

    percent_salary_hike = st.number_input(
        "Percent Salary Hike",
        min_value=0,
        max_value=30,
        value=15
    )

    performance_rating = st.number_input(
        "Performance Rating",
        min_value=1,
        max_value=5,
        value=3
    )


with col3:

    training_times_last_year = st.number_input(
        "Training Times Last Year",
        min_value=0,
        max_value=20,
        value=3
    )


st.divider()


predict_button = st.button(
    "🔮 Predict Attrition Risk",
    type="primary",
    use_container_width=True
)


if predict_button:

    income_experience_ratio = (
        monthly_income / (total_working_years + 1)
    )

    promotion_delay = int(
        years_since_last_promotion > years_in_current_role
    )

    engagement_score = (
        job_involvement
        + job_satisfaction
        + environment_satisfaction
        + relationship_satisfaction
        + work_life_balance
    )

    workload_stress = int(
        overtime == "Yes" and work_life_balance <= 2
    )


    employee = pd.DataFrame([{

        "Age": age,
        "BusinessTravel": business_travel,
        "Department": department,
        "JobRole": job_role,

        "MonthlyIncome": monthly_income,
        "OverTime": overtime,

        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": environment_satisfaction,

        "TotalWorkingYears": total_working_years,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,

        "JobInvolvement": job_involvement,
        "RelationshipSatisfaction": relationship_satisfaction,
        "WorkLifeBalance": work_life_balance,

        "NumCompaniesWorked": num_companies_worked,
        "JobLevel": job_level,
        "MaritalStatus": marital_status,

        "Gender": gender,
        "EducationField": education_field,
        "Education": education,

        "StockOptionLevel": stock_option_level,

        "DistanceFromHome": distance_from_home,

        "YearsWithCurrManager": years_with_curr_manager,

        "MonthlyRate": monthly_rate,
        "HourlyRate": hourly_rate,
        "DailyRate": daily_rate,

        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "TrainingTimesLastYear": training_times_last_year,

        "IncomeExperienceRatio": income_experience_ratio,
        "PromotionDelay": promotion_delay,
        "EngagementScore": engagement_score,
        "WorkloadStress": workload_stress

    }])


    try:

        X_processed = preprocessor.transform(employee)

        probability = model.predict_proba(
            X_processed
        )[0][1]


        if probability >= threshold:

            risk = "High Risk"
            emoji = "🔴"

        elif probability >= 0.30:

            risk = "Medium Risk"
            emoji = "🟡"

        else:

            risk = "Low Risk"
            emoji = "🟢"


        st.divider()

        st.subheader("🎯 Prediction Result")


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Attrition Probability",
                f"{probability:.2%}"
            )


        with col2:

            st.metric(
                "Risk Category",
                f"{emoji} {risk}"
            )


        if risk == "High Risk":

            st.error(
                "⚠️ This employee has a high probability "
                "of leaving the organization."
            )

        elif risk == "Medium Risk":

            st.warning(
                "⚠️ This employee has a moderate attrition risk."
            )

        else:

            st.success(
                "✅ This employee has a low attrition risk."
            )


        st.progress(float(probability))

        st.caption(
            f"Decision threshold used: {threshold}"
        )


    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )