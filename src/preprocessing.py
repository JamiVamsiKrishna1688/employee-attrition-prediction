import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def create_preprocessor(X):
    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_columns
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_columns
            )
        ]
    )

    return preprocessor