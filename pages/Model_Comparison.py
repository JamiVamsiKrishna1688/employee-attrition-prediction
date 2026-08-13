import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="Model Comparison",
    page_icon="⚖️",
    layout="wide"
)


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "attrition_model.pkl"
)


saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
threshold = saved_model["threshold"]
metrics = saved_model.get("metrics", {})


st.title("⚖️ Model Comparison")

st.markdown(
    "### Comparison and evaluation of the final employee attrition model"
)

st.divider()


st.subheader("🤖 Final Model")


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
        "Optimization",
        "F1-Score"
    )


st.divider()


st.subheader("📊 Model Performance")


accuracy = metrics.get(
    "accuracy",
    0
)

precision = metrics.get(
    "precision",
    0
)

recall = metrics.get(
    "recall",
    0
)

f1_score = metrics.get(
    "f1_score",
    0
)

roc_auc = metrics.get(
    "roc_auc",
    0
)


comparison_data = {
    "Model": [
        "Balanced Logistic Regression"
    ],

    "Accuracy": [
        accuracy
    ],

    "Precision": [
        precision
    ],

    "Recall": [
        recall
    ],

    "F1-Score": [
        f1_score
    ],

    "ROC-AUC": [
        roc_auc
    ]
}


comparison_df = pd.DataFrame(
    comparison_data
)


st.dataframe(
    comparison_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "ROC-AUC": "{:.4f}"
    }),
    width="stretch",
    hide_index=True
)


st.divider()


st.subheader("📈 Performance Metrics")


col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.metric(
        "Accuracy",
        f"{accuracy:.4f}"
    )


with col2:

    st.metric(
        "Precision",
        f"{precision:.4f}"
    )


with col3:

    st.metric(
        "Recall",
        f"{recall:.4f}"
    )


with col4:

    st.metric(
        "F1-Score",
        f"{f1_score:.4f}"
    )


with col5:

    st.metric(
        "ROC-AUC",
        f"{roc_auc:.4f}"
    )


st.divider()


st.subheader("📊 Metric Comparison")


chart_df = comparison_df.set_index(
    "Model"
)[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ]
]


st.bar_chart(
    chart_df
)


st.divider()


st.subheader("🎯 Threshold Comparison")


threshold_data = pd.DataFrame({
    "Threshold": [
        0.50,
        threshold
    ],

    "Type": [
        "Default Threshold",
        "Optimized Threshold"
    ]
})


st.dataframe(
    threshold_data,
    width="stretch",
    hide_index=True
)


st.info(
    f"""
    The model uses an optimized decision threshold of
    **{threshold:.2f}** instead of the default 0.50.

    The threshold was selected during training based on
    the F1-score calculated on the test set.
    """
)


st.divider()


st.subheader("🏆 Final Model")


st.success(
    f"""
    **Balanced Logistic Regression**

    Accuracy: **{accuracy:.4f}**

    Precision: **{precision:.4f}**

    Recall: **{recall:.4f}**

    F1-Score: **{f1_score:.4f}**

    ROC-AUC: **{roc_auc:.4f}**

    Optimized Threshold: **{threshold:.2f}**
    """
)


st.divider()


st.caption(
    "Employee Attrition Prediction | Model Comparison"
)