# drift/drift_report.py
# Reference = the data the current model was trained on (churn_v2.csv, column monthly_fee).
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURES = ["tenure_months", "monthly_fee", "contract", "internet_service", "support_calls"]


def shifted_requests(ref: pd.DataFrame, n: int = 500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cur = ref.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    cur["tenure_months"] = (cur["tenure_months"] * 0.4).round().astype(int)          # newer customers
    cur["monthly_fee"] = (cur["monthly_fee"] * 1.25 + rng.normal(0, 5, n)).round(2)  # higher prices
    cur.loc[rng.random(n) < 0.3, "contract"] = "month-to-month"                      # fewer long contracts
    return cur


ref = pd.read_csv(BASE_DIR / "churn_v2.csv")[FEATURES]
snapshot = Report([DataDriftPreset()]).run(reference_data=ref, current_data=shifted_requests(ref))
out_dir = BASE_DIR / "reports"
out_dir.mkdir(exist_ok=True)
snapshot.save_html(str(out_dir / "drift_report.html"))
print("saved reports/drift_report.html")
