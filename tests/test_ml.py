import json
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


# AI-assisted (Claude), checked by me
def test_clean_customers_leaves_input_unchanged():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_churn_rate_by_payment_mode(customers):
    rate = prep.churn_rate_by(customers, "payment_mode")
    assert rate.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}
    assert list(rate.index) == ["AutoPay", "Cash", "UPI"]


# AI-assisted (Claude), checked by me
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


# AI-assisted (Claude), checked by me
def test_pipeline_learns_medians_from_training_rows_only(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    pipe = train.build_pipeline(train.DummyClassifier()).fit(X_train, y_train)
    numbers = pipe.named_steps["prepare"].named_transformers_["numbers"]
    learned = numbers.named_steps["impute"].statistics_
    assert list(learned) == list(X_train[train.NUMERIC].median())


# AI-assisted (Claude), checked by me
def test_group_report_with_a_group_without_churners():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


# AI-assisted (Claude), checked by me
def test_train_main_saves_all_five_runs(tmp_path, monkeypatch):
    data = Path("data/customers.csv").resolve()
    monkeypatch.chdir(tmp_path)
    assert train.main([str(data)]) == 0
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert set(saved) == {"baseline", "logistic", "logistic_balanced", "tree", "leakage"}


def test_clean_text_removes_punctuation_and_extra_spaces():
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"


def test_train_and_evaluate_scores():
    model, metrics, X_test, y_test = tickets.train_and_evaluate(pd.read_csv("data/tickets.csv"))
    assert len(X_test) == len(y_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


@pytest.fixture(scope="module")
def ticket_model():
    df = pd.read_csv("data/tickets.csv")
    return tickets.build_text_model().fit(df["text"], df["category"])


# AI-assisted (Claude), checked by me
def test_top_words():
    # the expected words come from the model fitted on the 75% training split
    ticket_model = tickets.train_and_evaluate(pd.read_csv("data/tickets.csv"))[0]
    assert tickets.top_words(ticket_model, "no_connection", 3) == ["internet", "no", "no internet"]
    assert tickets.top_words(ticket_model, "billing") == ["bill", "for", "but", "payment", "month"]


# AI-assisted (Claude), checked by me
@pytest.mark.parametrize(
    "text, expected",
    [("Net not working since morning", ("no_connection", 1.0)), ("hello", ("needs_human", 0.36))],
)
def test_predict_ticket(ticket_model, text, expected):
    assert tickets.predict_ticket(ticket_model, text) == expected


# AI-assisted (Claude), checked by me
def test_tickets_main_without_text_shows_usage(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Usage: python tickets.py")


def test_apply_threshold_custom_threshold():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


# AI-assisted (Claude), checked by me
def test_split_and_scale_fits_scaler_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)
    assert (len(X_train), len(X_test), sum(y_test)) == (30, 10, 3)
    assert X_train.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)


def test_confusion_counts_order():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


# AI-assisted (Claude), checked by me
def test_precision_recall_values_and_zero_denominator():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1_is_the_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0
