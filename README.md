# Malligai Fibernet - churn model and ticket classifier

## How to run

Run every command from the top folder of the repository (Python 3.10 to 3.13).

```
python -m venv .venv
.venv\Scripts\activate        (Windows)
source .venv/bin/activate     (Mac/Linux)
pip install -r requirements.txt
```

## Commands

| Command | What it does |
|---|---|
| `python prep.py` | Cleans the customer data and writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Trains and compares the churn models and writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Sorts one support ticket, or sends it to a person when unsure |

Tests: `python -m pytest`
