"""Shared feature-engineering module for Tata Play Churn Prediction (Part B & Part D).

Both part_b.py and copilot.py import build_features() and the feature lists from
this module so training and single-subscriber re-scoring use identical feature
definitions and missing-value representations.
"""

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKAGE_FEATURES = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]


def build_features(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Join recharge-derived features as of 2026-03-31 onto subscriber rows.

    Preserves the row order of subs_df and converts any Python None values to
    np.nan so scikit-learn imputers handle SQLite-loaded rows identically to CSVs.
    """
    subs = subs_df.copy()
    if len(rech_df) > 0:
        rech = rech_df.copy()
        rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
        rech["status_lower"] = rech["status"].astype(str).str.strip().str.lower()
        rech_win = rech.loc[rech["recharge_date"] <= SNAPSHOT_DATE].copy()

        succ = rech_win.loc[rech_win["status_lower"] == "success"]
        fail = rech_win.loc[rech_win["status_lower"] == "failed"]

        n_succ = succ.groupby("subscriber_id").size().rename("n_success_6m")
        n_fail = fail.groupby("subscriber_id").size().rename("n_failed_6m")
        last_succ = succ.groupby("subscriber_id")["recharge_date"].max().rename("last_succ_date")

        subs = subs.merge(n_succ, on="subscriber_id", how="left")
        subs = subs.merge(n_fail, on="subscriber_id", how="left")
        subs = subs.merge(last_succ, on="subscriber_id", how="left")

        subs["n_success_6m"] = subs["n_success_6m"].fillna(0).astype(int)
        subs["n_failed_6m"] = subs["n_failed_6m"].fillna(0).astype(int)
        subs["recency_days"] = (SNAPSHOT_DATE - subs["last_succ_date"]).dt.days.astype(float)
        subs = subs.drop(columns=["last_succ_date"])
    else:
        subs["n_success_6m"] = 0
        subs["n_failed_6m"] = 0
        subs["recency_days"] = np.nan

    # Normalize None -> np.nan across feature columns (important for single-row SQLite DataFrames)
    for col in NUMERIC_FEATURES:
        if col in subs.columns:
            subs[col] = pd.to_numeric(subs[col], errors="coerce").astype(float)
    for col in CATEGORICAL_FEATURES:
        if col in subs.columns:
            subs[col] = subs[col].where(pd.notna(subs[col]), np.nan)

    return subs
