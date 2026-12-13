import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window is needed

import matplotlib.pyplot as plt
import pandas as pd

COUNT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text, so that cleaning sees exactly what is in the file."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    """Return a cleaned copy of raw (rules R1 to R8). raw itself is not changed."""
    # R1: strip spaces from every value (apply returns a new DataFrame)
    df = raw.apply(lambda column: column.str.strip())

    # R2: " PLUS " -> "Plus", "rural" -> "Rural"
    for name in ["plan", "area_type"]:
        df[name] = df[name].str.title()

    # R3: "Rs 1,099" -> 1099
    fee = df["monthly_fee"].str.replace("Rs", "").str.replace(",", "").str.strip()
    df["monthly_fee"] = fee.astype(int)

    # R4: yes/no -> 1/0; anything else becomes NaN and is dropped
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df[df["churned"].notna()]

    # R5: keep the first row of each customer_id
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure must be a whole number, 1 or more
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid = (tenure >= 1) & (tenure % 1 == 0)
    df = df[valid].copy()
    df["tenure_months"] = tenure[valid].astype(int)

    # R7: empty speeds stay NaN; the model pipeline fills them later
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"])

    # R8: integer columns and a fresh index 0, 1, 2, ...
    for name in COUNT_COLUMNS + ["churned"]:
        df[name] = df[name].astype(int)
    return df.reset_index(drop=True)


def churn_rate_by(df, column):
    """Churn rate in % for each value of column, 1 decimal, sorted A-Z / smallest first."""
    rate = df.groupby(column)["churned"].mean() * 100
    return rate.round(1).sort_index()


# AI-assisted (Claude), checked by me
def save_eda_chart(df, path):
    """Two bar charts side by side: churn % by payment mode and by support calls."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    charts = [
        ("payment_mode", "Payment mode"),
        ("support_calls_last_3m", "Support calls in the last 3 months"),
    ]
    for axis, (column, label) in zip(axes, charts):
        rate = churn_rate_by(df, column)
        bars = axis.bar(rate.index.astype(str), rate.values)
        axis.bar_label(bars, fmt="%.1f")
        axis.set_title(f"Churn % by {label.lower()}")
        axis.set_xlabel(label)
    axes[0].set_ylabel("Churn %")
    axes[0].margins(y=0.1)  # room for the numbers above the bars
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# AI-assisted (Claude), checked by me
def main(argv=None):
    """Clean the data, save the CSV and chart, and print the 4 summary lines."""
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)

    out = Path("out")
    out.mkdir(exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)
    save_eda_chart(clean, out / "eda.png")

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
