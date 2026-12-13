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
