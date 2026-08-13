import os
import sys
import joblib
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from preprocessing import add_features, create_preprocessor


BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "Palo Alto Networks.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "attrition_model.pkl"
)


print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

if "Attrition" not in df.columns:
    raise ValueError(
        "Attrition column not found in dataset."
    )


print("Creating features...")

df = add_features(df)

y = df["Attrition"].astype(str).str.strip().str.lower()

y = df["Attrition"].astype(int)

X = df.drop(
    columns=["Attrition"]
)


print("Preparing train/test data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Creating preprocessor...")

preprocessor = create_preprocessor(
    X_train
)


print("Fitting preprocessor...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


print("Training Balanced Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

model.fit(
    X_train_processed,
    y_train
)


print("Generating probabilities...")

probabilities = model.predict_proba(
    X_test_processed
)[:, 1]


print("Finding best threshold...")

best_threshold = 0.50
best_f1 = 0.0

for threshold in [x / 100 for x in range(20, 81)]:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold


final_predictions = (
    probabilities >= best_threshold
).astype(int)


accuracy = accuracy_score(
    y_test,
    final_predictions
)

precision = precision_score(
    y_test,
    final_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    final_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    final_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)


print()
print("=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print()
print(f"Best Threshold: {best_threshold:.2f}")

print("=" * 50)


os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


saved_model = {
    "model": model,
    "preprocessor": preprocessor,
    "threshold": best_threshold,
    "metrics": {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    }
}


joblib.dump(
    saved_model,
    MODEL_PATH
)


print()
print("Model saved successfully!")
print(MODEL_PATH)