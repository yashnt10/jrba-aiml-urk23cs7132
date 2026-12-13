import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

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


# AI-assisted (Claude), checked by me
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


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    """One row per group: size, actual and predicted churn %, and recall."""
    table = pd.DataFrame(
        {"group": list(groups), "actual": list(y_true), "predicted": list(y_pred)}
    )
    rows = {}
    for name, part in table.groupby("group"):  # groupby sorts the names A-Z
        churners = part[part["actual"] == 1]
        recall = (churners["predicted"] == 1).mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["actual"].mean()) * 100, 1),
            "predicted_churn_pct": round(float(part["predicted"].mean()) * 100, 1),
            "recall": round(float(recall), 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# AI-assisted (Claude), checked by me
def make_models():
    """The 4 models to compare."""
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


# AI-assisted (Claude), checked by me
def format_result(name, result):
    """One printed line for one model."""
    return (
        f"{name:<18} accuracy={result['accuracy']:.3f} precision={result['precision']:.3f} "
        f"recall={result['recall']:.3f} f1={result['f1']:.3f} confusion={result['confusion']}"
    )


# AI-assisted (Claude), checked by me
def area_averages(df):
    """Average of each number column for Rural and Urban: everyone, and leavers only."""
    everyone = df.groupby("area_type")[NUMERIC].mean().T
    leavers = df[df[TARGET] == 1].groupby("area_type")[NUMERIC].mean().T
    return pd.concat({"all": everyone, "left": leavers}, axis=1).round(2)


# AI-assisted (Claude), checked by me
def main(argv=None):
    """Train and compare the models, run the leakage and fairness checks, save results."""
    argv = sys.argv[1:] if argv is None else argv
    df = clean_customers(load_raw(argv[0] if argv else "data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  Test churners: {y_test.sum()}")

    results, pipes = {}, {}
    for name, model in make_models().items():
        pipes[name] = build_pipeline(model).fit(X_train, y_train)
        results[name] = evaluate(pipes[name], X_test, y_test)
        print(format_result(name, results[name]))

    # Cross-validation uses the training rows only
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balanced = build_pipeline(make_models()["logistic_balanced"])
    scores = cross_val_score(balanced, X_train, y_train, cv=folds, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced): {scores.mean():.3f} \u00b1 {scores.std():.3f}")

    # Leakage experiment: final_bill_raised is only known after a customer has left
    leaky_categorical = CATEGORICAL + ["final_bill_raised"]
    a_train, a_test, b_train, b_test = split_data(df, NUMERIC + leaky_categorical)
    leaky = build_pipeline(make_models()["logistic"], categorical=leaky_categorical)
    results["leakage"] = evaluate(leaky.fit(a_train, b_train), a_test, b_test)
    print(format_result("leakage run", results["leakage"]))

    # Fairness: area_type is not a feature, but we compare results by area_type
    predicted = pipes["logistic_balanced"].predict(X_test)
    print("\nlogistic_balanced by area_type (test rows):")
    print(group_report(y_test, predicted, df.loc[X_test.index, "area_type"]).to_string())

    print("\nAverages by area_type (all cleaned customers, and only those who left):")
    print(area_averages(df).to_string())

    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
