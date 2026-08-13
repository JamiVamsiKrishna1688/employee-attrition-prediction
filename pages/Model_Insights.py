import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np


st.set_page_config(
    page_title="Model Insights",
    page_icon="🧠",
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


st.title("🧠 Model Insights")

st.subheader(
    "Understand the factors influencing employee attrition"
)

st.divider()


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
        "Employees Analyzed",
        len(df)
    )


st.divider()


st.subheader("📊 Feature Importance")


feature_importance = None


try:

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    coefficients = model.coef_[0]


    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients
    })


    feature_importance["Absolute Impact"] = (
        feature_importance["Coefficient"].abs()
    )


    feature_importance = (
        feature_importance
        .sort_values(
            "Absolute Impact",
            ascending=False
        )
    )


    st.write(
        "Positive coefficients increase predicted attrition "
        "risk, while negative coefficients reduce predicted "
        "attrition risk."
    )


    top_features = (
        feature_importance
        .head(15)
        .sort_values(
            "Coefficient"
        )
    )


    st.bar_chart(
        top_features.set_index(
            "Feature"
        )["Coefficient"]
    )


except Exception as e:

    st.warning(
        "Feature importance could not be extracted "
        "from the saved model."
    )


st.divider()


st.subheader(
    "🔴 Factors Increasing Attrition Risk"
)


if feature_importance is not None:

    risk_factors = (
        feature_importance[
            feature_importance["Coefficient"] > 0
        ]
        .sort_values(
            "Coefficient",
            ascending=False
        )
        .head(10)
    )


    risk_factors = risk_factors[
        ["Feature", "Coefficient"]
    ].copy()


    risk_factors["Coefficient"] = (
        risk_factors["Coefficient"]
        .round(4)
    )


    st.dataframe(
        risk_factors,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Risk factor analysis is not available."
    )


st.divider()


st.subheader(
    "🟢 Factors Reducing Attrition Risk"
)


if feature_importance is not None:

    protective_factors = (
        feature_importance[
            feature_importance["Coefficient"] < 0
        ]
        .sort_values(
            "Coefficient",
            ascending=True
        )
        .head(10)
    )


    protective_factors = protective_factors[
        ["Feature", "Coefficient"]
    ].copy()


    protective_factors["Coefficient"] = (
        protective_factors["Coefficient"]
        .round(4)
    )


    st.dataframe(
        protective_factors,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Protective factor analysis is not available."
    )


st.divider()


st.subheader(
    "📈 Attrition Probability Distribution"
)


probability_distribution = pd.cut(
    df["AttritionProbability"],
    bins=[
        0,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        1.00
    ],
    include_lowest=True
).value_counts().sort_index()


probability_distribution.index = [
    str(interval)
    for interval in probability_distribution.index
]


st.bar_chart(
    probability_distribution
)


st.divider()


st.subheader(
    "🎯 Risk Category Summary"
)


risk_summary = (
    df.groupby("RiskCategory")
    .agg(
        Employees=(
            "RiskCategory",
            "count"
        ),
        AverageProbability=(
            "AttritionProbability",
            "mean"
        )
    )
    .reindex(
        [
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ]
    )
)


risk_summary["AverageProbability"] = (
    risk_summary["AverageProbability"] * 100
).round(2)


risk_summary = risk_summary.rename(
    columns={
        "AverageProbability":
            "Average Probability (%)"
    }
)


st.dataframe(
    risk_summary,
    width="stretch"
)


st.divider()


st.subheader(
    "💡 Model Interpretation"
)


st.write(
    """
    The model estimates the probability that an employee may
    leave the organization based on their demographic,
    job-related, satisfaction, experience, and
    compensation-related information.
    """
)


st.write(
    f"""
    Employees with a predicted probability of **{threshold:.2f}**
    or higher are classified as **High Risk** by the model.
    Employees between **0.30 and {threshold:.2f}** are classified
    as **Medium Risk**, while employees below **0.30** are
    classified as **Low Risk**.
    """
)


st.divider()


st.caption(
    f"Final model: Balanced Logistic Regression | "
    f"Decision Threshold: {threshold:.2f}"
)