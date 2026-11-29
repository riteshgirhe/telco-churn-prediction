"""Turn raw customer inputs into a churn probability, reasons, and a business recommendation."""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.explain import contributions, top_reasons
from src.features import ADDONS, add_features
from src.roi import break_even_probability, expected_gain

ROOT = Path(__file__).resolve().parents[1]


def load_artifacts():
    pipe = joblib.load(ROOT / "models" / "best_pipeline.joblib")
    features = json.load(open(ROOT / "reports" / "best_model.json"))["features"]
    bg = joblib.load(ROOT / "models" / "explain_background.joblib")
    assume = json.load(open(ROOT / "reports" / "final_policy.json"))["assumptions"]
    return pipe, features, bg, assume


def clean_inputs(raw):
    """Apply the same cleaning rules as the training data."""
    d = dict(raw)
    if d["InternetService"] == "No":
        for c in ADDONS:
            d[c] = "No"
    if d["PhoneService"] == "No":
        d["MultipleLines"] = "No"
    if not d.get("TotalCharges"):                      # 0 or missing: estimate from tenure
        d["TotalCharges"] = d["tenure"] * d["MonthlyCharges"]
    return pd.DataFrame([d])


def score_customer(raw, artifacts):
    pipe, features, bg, assume = artifacts
    row = add_features(clean_inputs(raw))
    X = row[features]
    p = float(pipe.predict_proba(X)[0, 1])
    contrib = contributions(pipe, X, bg)
    up, down = top_reasons(contrib, X.iloc[0])
    mc = float(raw["MonthlyCharges"])
    return {"probability": p,
            "break_even": float(break_even_probability(mc, assume)),
            "expected_gain": float(expected_gain(p, mc, assume)),
            "reasons_up": up, "reasons_down": down,
            "assumptions": assume}