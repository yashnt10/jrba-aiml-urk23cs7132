from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """75/25 split with the same share of churners in both parts."""
    return train_test_split(
        df[features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42
    )


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessing and model in one Pipeline, so fit() learns from training rows only."""
    number_steps = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    prepare = ColumnTransformer(
        [
            ("numbers", number_steps, numeric),
            ("text", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("prepare", prepare), ("model", model)])


# AI-assisted (Claude), checked by me
def evaluate(pipe, X_test, y_test):
    """Scores for class 1 (churn) and the confusion matrix [[TN, FP], [FN, TP]]."""
    predicted = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 3),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
    }
