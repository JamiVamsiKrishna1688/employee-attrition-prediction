import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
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
metrics = saved_model["metrics"]

accuracy = metrics["accuracy"]
precision = metrics["precision"]
recall = metrics["recall"]
f1_score = metrics["f1_score"]
roc_auc = metrics["roc_auc"]

st.title("📊 Model Performance")

st.subheader(
    "Performance evaluation of the final Employee Attrition model"
)

st.divider()

st.subheader("🤖 Final Model")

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

st.subheader("🎯 What Do These Metrics Mean?")

metric_data = {
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1_score,
        roc_auc
    ],
    "Meaning": [
        "Percentage of all predictions that were correct.",
        "Among employees predicted to leave, how many actually left.",
        "Among employees who actually left, how many were detected.",
        "Balance between precision and recall.",
        "Ability of the model to distinguish employees who leave from those who stay."
    ]
}

metrics_df = pd.DataFrame(metric_data)

st.dataframe(
    metrics_df,
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("🔲 Confusion Matrix")

st.write(
    f"The confusion matrix shows model predictions "
    f"using the optimized threshold of {threshold:.2f}."
)

df = pd.read_csv(DATA_PATH)

y_true = df["Attrition"].astype(int)

from src.preprocessing import add_features

df = add_features(df)

X = df.drop(columns=["Attrition"])

X_processed = preprocessor.transform(X)

probabilities = model.predict_proba(
    X_processed
)[:, 1]

y_pred = (
    probabilities >= threshold
).astype(int)

cm = confusion_matrix(
    y_true,
    y_pred
)

fig, ax = plt.subplots(figsize=(7, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stayed", "Left"]
)

disp.plot(
    ax=ax,
    values_format="d",
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    f"Balanced Logistic Regression - Threshold {threshold:.2f}"
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

plt.close(fig)

st.divider()

st.subheader("📋 Confusion Matrix Interpretation")

tn, fp, fn, tp = cm.ravel()

col1, col2 = st.columns(2)

with col1:
    st.info(
        f"""
        **True Negatives: {tn}**

        Employees who stayed and were correctly
        predicted as staying.
        """
    )

    st.warning(
        f"""
        **False Positives: {fp}**

        Employees who stayed but were predicted
        as leaving.
        """
    )

with col2:
    st.success(
        f"""
        **True Positives: {tp}**

        Employees who left and were correctly
        identified by the model.
        """
    )

    st.error(
        f"""
        **False Negatives: {fn}**

        Employees who left but were predicted
        as staying.
        """
    )

st.divider()

st.subheader("⚖️ Precision vs Recall")

comparison_data = {
    "Metric": [
        "Precision",
        "Recall",
        "F1-Score"
    ],
    "Score": [
        precision,
        recall,
        f1_score
    ]
}

comparison_df = pd.DataFrame(
    comparison_data
)

st.bar_chart(
    comparison_df.set_index("Metric")
)

st.divider()

st.subheader("💡 Model Interpretation")

st.write(
    f"""
    The final Balanced Logistic Regression model achieves an
    **ROC-AUC of {roc_auc:.4f}**, indicating that the model has
    a good ability to distinguish between employees who are
    likely to leave and those who are likely to stay.
    """
)

st.write(
    f"""
    The optimized decision threshold is **{threshold:.2f}**.
    This threshold was selected during threshold tuning to
    improve the balance between precision and recall.
    """
)

st.write(
    f"""
    The model achieves a recall of **{recall:.4f}**, meaning it
    identifies approximately **{recall * 100:.2f}%** of employees
    who actually leave.
    """
)

st.divider()

st.subheader("🏆 Final Model Summary")

st.success(
    f"""
    **Balanced Logistic Regression**

    Accuracy: {accuracy:.4f}

    Precision: {precision:.4f}

    Recall: {recall:.4f}

    F1-Score: {f1_score:.4f}

    ROC-AUC: {roc_auc:.4f}

    Optimized Threshold: {threshold:.2f}
    """
)

st.divider()

st.caption(
    "Employee Attrition Prediction | Final Model Evaluation"
)