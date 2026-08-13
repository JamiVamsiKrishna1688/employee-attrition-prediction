import os
import joblib
import pandas as pd

from preprocessing import add_features


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "attrition_model.pkl"
)


def load_model():
    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["model"]
    preprocessor = saved_model["preprocessor"]
    threshold = saved_model["threshold"]

    return model, preprocessor, threshold


def assign_risk(probability):
    if probability < 0.30:
        return "Low Risk"

    elif probability <= 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


def predict_employee(input_data):
    model, preprocessor, threshold = load_model()

    input_data = input_data.copy()

    input_data = add_features(input_data)

    X_processed = preprocessor.transform(input_data)

    probability = model.predict_proba(
        X_processed
    )[0, 1]

    prediction = int(
        probability >= threshold
    )

    risk = assign_risk(probability)

    return probability, prediction, risk


def predict_dataframe(df):
    model, preprocessor, threshold = load_model()

    df = df.copy()

    df = add_features(df)

    if "Attrition" in df.columns:
        X = df.drop(
            columns=["Attrition"]
        )
    else:
        X = df.copy()

    X_processed = preprocessor.transform(X)

    probabilities = model.predict_proba(
        X_processed
    )[:, 1]

    result = df.copy()

    result["AttritionProbability"] = probabilities

    result["RiskCategory"] = (
        result["AttritionProbability"]
        .apply(assign_risk)
    )

    result["PredictedAttrition"] = (
        result["AttritionProbability"] >= threshold
    ).astype(int)

    return result