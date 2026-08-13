import streamlit as st


st.set_page_config(
    page_title="Employee Attrition AI",
    page_icon="👨‍💼",
    layout="wide"
)


st.title("👨‍💼 Employee Attrition AI")

st.subheader(
    "AI-powered Employee Attrition Risk Prediction System"
)

st.write(
    """
    This application uses machine learning to identify employees
    who may be at risk of leaving an organization.
    """
)

st.divider()


col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Dataset Size",
        "1,470 Employees"
    )

with col2:
    st.metric(
        "Final Model",
        "Logistic Regression"
    )

with col3:
    st.metric(
        "ROC-AUC",
        "80.65%"
    )


st.divider()

st.header("🚀 What can you do?")

st.write(
    """
    Use the navigation menu on the left to explore the application.
    """
)

st.markdown(
    """
    ### 📊 Dashboard
    View overall employee attrition risk statistics.

    ### 🔍 Employee Prediction
    Enter employee information and predict their attrition risk.

    ### 🚨 High-Risk Employees
    Identify employees with the highest predicted attrition probability.

    ### 📈 Risk Analysis
    Explore attrition risk across departments, job roles and other factors.

    ### 🧠 Model Insights
    Understand model performance and the most important features.

    ### ℹ️ About
    Learn about the dataset, methodology and technologies used.
    """
)

st.divider()

st.info(
    "💡 Use the sidebar to navigate between different sections of the application."
)

st.caption(
    "Employee Attrition Prediction System | Machine Learning Project"
)