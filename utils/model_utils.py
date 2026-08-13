import os
import joblib
import pandas as pd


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


def load_model():

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["model"]
    preprocessor = saved_model["preprocessor"]
    threshold = saved_model["threshold"]

    return model, preprocessor, threshold


def load_data():

    df = pd.read_csv(DATA_PATH)

    return df


def add_features(df):

    df = df.copy()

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

    return df


def predict_dataframe(df):

    model, preprocessor, threshold = load_model()

    df = add_features(df)

    if "Attrition" in df.columns:
        X = df.drop(columns=["Attrition"])
    else:
        X = df.copy()

    X_processed = preprocessor.transform(X)

    probabilities = model.predict_proba(
        X_processed
    )[:, 1]

    result = df.copy()

    result["AttritionProbability"] = probabilities

    result["RiskCategory"] = result[
        "AttritionProbability"
    ].apply(assign_risk)

    result["PredictedAttrition"] = (
        result["AttritionProbability"] >= threshold
    ).astype(int)

    return result


def assign_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability <= 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


def predict_employee(input_data):

    model, preprocessor, threshold = load_model()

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