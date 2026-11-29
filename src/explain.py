"""Plain-language explanations for a logistic regression pipeline.

For a linear model, the SHAP value of a feature is: coefficient * (value - average value).
We compute it directly, so the app does not need the shap library.
"""
import numpy as np
import pandas as pd


def to_dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def transform(pipe, X):
    return to_dense(pipe.named_steps["prep"].transform(X))


def prettify(name, cat_cols):
    name = name.split("__", 1)[1]                      # drop the num__ / cat__ prefix
    for c in cat_cols:
        if name.startswith(c + "_"):
            return f"{c} = {name[len(c) + 1:]}"
    return name


def group_name(pretty):
    return pretty.split(" = ")[0]


def build_background(pipe, X_train):
    """Average transformed value of every feature in the training data, plus readable names."""
    prep = pipe.named_steps["prep"]
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    names = [prettify(n, cat_cols) for n in prep.get_feature_names_out()]
    return {"means": transform(pipe, X_train).mean(axis=0), "names": names}


def contribution_matrix(pipe, X, bg):
    """Contribution of each transformed feature to each row's log-odds of churn."""
    coef = pipe.named_steps["model"].coef_[0]
    return coef * (transform(pipe, X) - bg["means"])


def base_value(pipe, bg):
    """Average log-odds over the training data."""
    m = pipe.named_steps["model"]
    return float(m.intercept_[0] + m.coef_[0] @ bg["means"])


def contributions(pipe, X, bg):
    return pd.Series(contribution_matrix(pipe, X, bg)[0], index=bg["names"])


FRIENDLY = {"tenure": "Tenure (months)", "MonthlyCharges": "Monthly charge ($)",
            "is_month_to_month": "Month-to-month contract", "is_autopay": "Automatic payment",
            "has_protection": "Has online security or tech support", "has_family": "Has partner or dependents",
            "is_new": "New customer (12 months or less)", "num_services": "Number of services",
            "addon_count": "Number of add-ons", "charge_gap": "Bill vs usual spend ($)",
            "avg_monthly_spend": "Usual monthly spend ($)", "charge_per_service": "Charge per service ($)",
            "streams": "Streams TV or movies", "has_internet": "Has internet service"}
BINARY = {"is_month_to_month", "is_autopay", "has_protection", "has_family", "is_new", "streams", "has_internet"}


def top_reasons(contrib, row, k=3):
    """Group one-hot columns back to the original feature and return the strongest up/down drivers."""
    g = contrib.groupby(contrib.index.map(group_name)).sum()

    def label(c):
        name = FRIENDLY.get(c, c)
        if c not in row.index:
            return name
        v = row[c]
        if c in BINARY:
            v = "Yes" if v == 1 else "No"
        elif isinstance(v, float):
            v = round(v, 1)
        return f"{name}: {v}"

    up = g[g > 0].sort_values(ascending=False).head(k)
    down = g[g < 0].sort_values().head(k)
    return ({label(c): float(v) for c, v in up.items()},
            {label(c): float(v) for c, v in down.items()})