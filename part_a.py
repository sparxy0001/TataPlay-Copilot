"""Part A: Data Foundation — Audit, Clean, Store, and Query.

Reads raw CSV exports from data/raw/, audits data quality issues, cleans
subscribers and recharges without imputing missing values, writes clean CSVs
to data/clean/, loads them into SQLite data/tataplay.db, and executes the four
analytical queries in sql/queries.sql.
"""

import os
import shutil
import sqlite3
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_raw(subs_raw: pd.DataFrame, rech_raw: pd.DataFrame) -> None:
    """Print detailed audit statistics for raw subscribers and recharges."""
    print("=== RAW AUDIT: subscribers.csv ===")
    print(f"Shape: {subs_raw.shape}")
    print("Dtypes:")
    for col, dt in subs_raw.dtypes.items():
        print(f"  {col}: {dt}")
    print("Missing values:")
    for col in subs_raw.columns:
        cnt = int(subs_raw[col].isna().sum())
        pct = 100.0 * cnt / len(subs_raw)
        print(f"  {col}: {cnt} ({pct:.2f}%)")

    n_dup_subs = int(subs_raw.duplicated().sum())
    n_distinct_sid = int(subs_raw["subscriber_id"].nunique(dropna=True))
    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    n_blank_age = int(subs_raw["age"].isna().sum())
    n_bad_age = int(((age_num < 10) | (age_num > 100)).sum())
    n_blank_pay = int(subs_raw["payment_mode"].isna().sum())
    n_raw_city = int(subs_raw["city"].nunique(dropna=True))
    n_raw_auto = int(subs_raw["auto_renew"].nunique(dropna=True))
    n_blank_nxt = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    print("Audit Checkpoints (subscribers):")
    print(f"  rows={len(subs_raw)}, exact_duplicates={n_dup_subs}, distinct_subscriber_id={n_distinct_sid}")
    print(f"  blank_age={n_blank_age}, age_outside_10_100={n_bad_age}, blank_payment_mode={n_blank_pay}")
    print(f"  distinct_raw_city={n_raw_city}, distinct_raw_auto_renew={n_raw_auto}, blank_next_cycle={n_blank_nxt}")

    print("\n=== RAW AUDIT: recharges.csv ===")
    print(f"Shape: {rech_raw.shape}")
    print("Dtypes:")
    for col, dt in rech_raw.dtypes.items():
        print(f"  {col}: {dt}")
    print("Missing values:")
    for col in rech_raw.columns:
        cnt = int(rech_raw[col].isna().sum())
        pct = 100.0 * cnt / len(rech_raw)
        print(f"  {col}: {cnt} ({pct:.2f}%)")

    n_dup_rech = int(rech_raw.duplicated().sum())
    n_distinct_rid = int(rech_raw["recharge_id"].nunique(dropna=True))
    amt_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    n_non_num_amt = int(amt_num.isna().sum())
    n_raw_status = int(rech_raw["status"].nunique(dropna=True))
    orphan_mask = ~rech_raw["subscriber_id"].isin(set(subs_raw["subscriber_id"].dropna()))
    n_orphan = int(orphan_mask.sum())

    print("Audit Checkpoints (recharges):")
    print(f"  rows={len(rech_raw)}, exact_duplicates={n_dup_rech}, distinct_recharge_id={n_distinct_rid}")
    print(f"  non_numeric_amount_inr={n_non_num_amt}, distinct_raw_status={n_raw_status}, orphan_rows={n_orphan}")


def clean_subscribers(subs_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean subscribers without imputing missing values, preserving row order."""
    df = subs_raw.copy()
    before = len(df)
    df = df.drop_duplicates().copy()
    print(f"\n=== CLEAN SUBSCRIBERS ===")
    print(f"Dropped exact duplicate rows: {before - len(df)} (remaining: {len(df)})")

    city_norm = df["city"].astype(str).str.strip().str.lower()
    mapped_city = city_norm.map(CITY_MAP)
    city_changed = int((df["city"] != mapped_city).sum())
    df["city"] = mapped_city
    print(f"Standardised city values changed: {city_changed}")

    auto_norm = df["auto_renew"].astype(str).str.strip().str.lower()
    mapped_auto = auto_norm.map(AUTO_RENEW_MAP)
    auto_changed = int((df["auto_renew"] != mapped_auto).sum())
    df["auto_renew"] = mapped_auto
    print(f"Standardised auto_renew values changed: {auto_changed}")

    age_num = pd.to_numeric(df["age"], errors="coerce")
    bad_age_mask = (age_num < 10) | (age_num > 100)
    n_bad_age = int(bad_age_mask.sum())
    df["age"] = age_num.where(~bad_age_mask, np.nan)
    print(f"Impossible ages set to NaN: {n_bad_age}")

    # Verify checkpoints
    print("City counts:", df["city"].value_counts().to_dict())
    print("auto_renew counts:", df["auto_renew"].value_counts().to_dict())
    print(
        f"Remaining missing: age={int(df['age'].isna().sum())}, "
        f"payment_mode={int(df['payment_mode'].isna().sum())}"
    )
    churned_n = int(df["churned"].sum())
    print(f"Churned subscribers: {churned_n} ({100.0 * churned_n / len(df):.2f}%)")
    return df


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> pd.DataFrame:
    """Clean recharges without imputing missing values, preserving row order."""
    df = rech_raw.copy()
    before = len(df)
    df = df.drop_duplicates().copy()
    dups_removed = before - len(df)

    valid_sids = set(subs_clean["subscriber_id"])
    orphan_mask = ~df["subscriber_id"].isin(valid_sids)
    orphans_removed = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].copy()

    print(f"\n=== CLEAN RECHARGES ===")
    print(f"Dropped duplicate rows: {dups_removed}; dropped orphan rows: {orphans_removed}; remaining: {len(df)}")

    status_lower = df["status"].astype(str).str.strip().str.lower()
    status_changed = int((df["status"] != status_lower).sum())
    df["status"] = status_lower
    print(f"Lower-cased status values changed: {status_changed}")

    amt_num = pd.to_numeric(df["amount_inr"], errors="coerce")
    bad_amt_mask = amt_num.isna()
    n_rebuilt = int(bad_amt_mask.sum())
    sub_price_map = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    rebuilt_vals = df.loc[bad_amt_mask, "subscriber_id"].map(sub_price_map)
    df["amount_inr"] = amt_num.where(~bad_amt_mask, rebuilt_vals).astype(float)
    # If all amounts are integer-valued, keep clean numeric representation
    if (df["amount_inr"] % 1 == 0).all():
        df["amount_inr"] = df["amount_inr"].astype(int)
    print(f"Rebuilt non-numeric amount_inr values: {n_rebuilt}")

    df["recharge_date"] = pd.to_datetime(df["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("Status counts:", df["status"].value_counts().to_dict())
    total_success_amt = int(df.loc[df["status"] == "success", "amount_inr"].sum())
    print(f"Total successful recharge amount INR: {total_success_amt:,}")
    return df


def store_and_query(subs_clean: pd.DataFrame, rech_clean: pd.DataFrame, plans_df: pd.DataFrame) -> None:
    """Store clean tables in SQLite and execute the four SQL queries."""
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subs_clean.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech_clean.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    try:
        subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            sql_text = f.read()

        # Split statements cleanly by semicolon
        statements = [s.strip() for s in sql_text.split(";") if s.strip()]
        assert len(statements) == 4, f"Expected 4 SQL statements, found {len(statements)}"

        print("\n=== SQL QUERY RESULTS ===")
        # Q1
        q1_df = pd.read_sql_query(statements[0], conn)
        print("\n-- Q1: Revenue by plan --")
        print(q1_df.to_string(index=False))

        # Confirm one row with pandas groupby
        merged = (
            rech_clean.loc[rech_clean["status"] == "success"]
            .merge(subs_clean[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
            .merge(plans_df[["plan_id", "plan_name"]], on="plan_id", how="inner")
        )
        pd_q1 = (
            merged.groupby("plan_name")
            .agg(
                total_revenue_inr=("amount_inr", "sum"),
                avg_recharge_inr=("amount_inr", "mean"),
                distinct_subscribers=("subscriber_id", "nunique"),
            )
            .sort_values("total_revenue_inr", ascending=False)
            .reset_index()
        )
        pd_q1["avg_recharge_inr"] = pd_q1["avg_recharge_inr"].round(2)
        print("Pandas groupby check (top row):", pd_q1.iloc[0].to_dict())

        # Q2
        q2_df = pd.read_sql_query(statements[1], conn)
        n_q2 = len(q2_df)
        n_q2_ten0 = int((q2_df["tenure_months"] == 0).sum())
        print(f"\n-- Q2: Subscribers who never successfully recharged --")
        print(f"Total: {n_q2}, with tenure_months=0: {n_q2_ten0}")

        # Q3
        q3_df = pd.read_sql_query(statements[2], conn)
        print("\n-- Q3: City rank=1 counts --")
        rank1_counts = q3_df.loc[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        row1_counts = q3_df.loc[q3_df["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("RANK()=1 per city:", rank1_counts)
        print("ROW_NUMBER()=1 per city:", row1_counts)
        print("Kolkata first 4 rows:")
        print(q3_df.loc[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

        # Q4
        q4_df = pd.read_sql_query(statements[3], conn)
        print("\n-- Q4: Running total for TP00010 --")
        print(q4_df.to_string(index=False))
        print(f"Rows: {len(q4_df)}, final running_total: {int(q4_df['running_total'].iloc[-1])}")
    finally:
        conn.close()


def main() -> None:
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))
    plans_df = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_raw(subs_raw, rech_raw)
    subs_clean = clean_subscribers(subs_raw)
    rech_clean = clean_recharges(rech_raw, subs_clean)
    store_and_query(subs_clean, rech_clean, plans_df)


if __name__ == "__main__":
    main()
