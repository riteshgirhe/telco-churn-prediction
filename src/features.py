"""Feature engineering shared by the notebooks and the app."""
import numpy as np
import pandas as pd

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df):
    """Row-wise features only, so it is safe to apply before the train/test split."""
    d = df.copy()

    d["tenure_band"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72],
                              labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)

    d["addon_count"] = (d[ADDONS] == "Yes").sum(axis=1)
    d["has_internet"] = (d["InternetService"] != "No").astype(int)
    d["num_services"] = (d["PhoneService"] == "Yes").astype(int) + d["has_internet"] + d["addon_count"]

    d["has_protection"] = ((d["OnlineSecurity"] == "Yes") | (d["TechSupport"] == "Yes")).astype(int)
    d["streams"] = ((d["StreamingTV"] == "Yes") | (d["StreamingMovies"] == "Yes")).astype(int)
    d["has_family"] = ((d["Partner"] == "Yes") | (d["Dependents"] == "Yes")).astype(int)

    d["is_autopay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["is_new"] = (d["tenure"] <= 12).astype(int)

    # average bill so far; brand-new customers (tenure 0) fall back to the current bill
    d["avg_monthly_spend"] = np.where(d["tenure"] > 0,
                                      d["TotalCharges"] / d["tenure"].replace(0, np.nan),
                                      d["MonthlyCharges"])
    d["charge_gap"] = d["MonthlyCharges"] - d["avg_monthly_spend"]   # positive = paying more than before
    d["charge_per_service"] = d["MonthlyCharges"] / d["num_services"].clip(lower=1)
    return d


ENGINEERED = ["tenure_band", "addon_count", "has_internet", "num_services", "has_protection",
              "streams", "has_family", "is_autopay", "is_month_to_month", "is_new",
              "avg_monthly_spend", "charge_gap", "charge_per_service"]