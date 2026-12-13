from pathlib import Path

import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

# ---- my own tests below ----


def test_clean_customers_leaves_input_unchanged():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_churn_rate_by_payment_mode(customers):
    rate = prep.churn_rate_by(customers, "payment_mode")
    assert rate.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}
    assert list(rate.index) == ["AutoPay", "Cash", "UPI"]


def test_prep_main_prints_and_writes_files(tmp_path, monkeypatch, capsys):
    data = Path("data/customers.csv").resolve()
    monkeypatch.chdir(tmp_path)  # so out/ is created in a temporary folder
    assert prep.main([str(data)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Raw rows: 621",
        "Clean rows: 600",
        "Churn rate: 26.3%",
        "Missing avg_speed_mbps: 31",
    ]
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_features_have_no_ids_area_or_leakage():
    banned = {"customer_id", "area", "area_type", "final_bill_raised", "churned"}
    assert banned.isdisjoint(train.FEATURES)


def test_split_sizes_and_churners(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert (len(X_train), len(X_test), y_test.sum()) == (450, 150, 40)


def test_pipeline_learns_medians_from_training_rows_only(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    pipe = train.build_pipeline(train.DummyClassifier()).fit(X_train, y_train)
    numbers = pipe.named_steps["prepare"].named_transformers_["numbers"]
    learned = numbers.named_steps["impute"].statistics_
    assert list(learned) == list(X_train[train.NUMERIC].median())
