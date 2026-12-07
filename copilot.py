"""Part D (Task 5): Tata Play Retention Copilot.

Combines SQLite data (Part A), shared feature engineering + saved churn model
(Part B), subscriber segments and priority list (Part C), and ChromaDB policy
retrieval + Pydantic-validated retention brief generation (Part D).
"""

import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import llm_client
import mock_llm
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from rag import POLICIES_DIR, PolicyStore

DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")
OUT_PATH = os.path.join("outputs", "retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    """Validated retention brief schema."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> Literal["High", "Medium", "Low"]:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def _load_resources():
    """Load shared model, segments table, policy store, and valid policy filenames."""
    model = joblib.load(MODEL_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)
    seg_map = segments_df.set_index("subscriber_id")["segment_name"].to_dict()
    store = PolicyStore(POLICIES_DIR, chunk_size=400, overlap=60, collection_name="copilot_policies")
    valid_policy_files = {
        fn for fn in os.listdir(POLICIES_DIR) if fn.endswith(".txt")
    }
    return model, seg_map, store, valid_policy_files


_RESOURCES = None


def _get_resources():
    """Lazily cache loaded model, segments, and ChromaDB store for build_brief()."""
    global _RESOURCES
    if _RESOURCES is None:
        _RESOURCES = _load_resources()
    return _RESOURCES


def build_brief(
    subscriber_id: str,
    expected_prob: float | None = None,
) -> dict:
    """Build and validate a retention brief for one subscriber from DB, model, segments, and RAG."""
    model, seg_map, store, valid_policy_files = _get_resources()
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    conn = sqlite3.connect(DB_PATH)
    try:
        # (i) Read tenure_months and n_failed_6m from SQLite using SQL (NULL sums -> 0)
        sql_summary = """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE
                    WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1
                    ELSE 0
                END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
        """
        summary_df = pd.read_sql_query(sql_summary, conn, params=(subscriber_id,))
        if len(summary_df) == 0:
            raise ValueError(f"Subscriber {subscriber_id} not found in SQLite database.")
        tenure_months = int(summary_df["tenure_months"].iloc[0])
        n_failed_6m = int(summary_df["n_failed_6m"].iloc[0])

        sub_row = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_rows = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
    finally:
        conn.close()

    # Convert None -> NaN and build identical feature vector via shared features.py
    sub_row = sub_row.replace({None: np.nan})
    feat_df = build_features(sub_row, rech_rows)
    assert int(feat_df["tenure_months"].iloc[0]) == tenure_months
    assert int(feat_df["n_failed_6m"].iloc[0]) == n_failed_6m

    # (ii) Re-score with saved Part B model and verify agreement with file probability
    rescore_prob = float(model.predict_proba(feat_df[feature_cols])[:, 1][0])
    if expected_prob is not None:
        assert abs(expected_prob - rescore_prob) <= 1e-4, (
            f"{subscriber_id}: file prob {expected_prob} != re-scored {rescore_prob}"
        )
        churn_prob = float(expected_prob)
    else:
        churn_prob = rescore_prob
    risk_band = derive_risk_band(churn_prob)

    # (iii) Segment name from Part C
    segment_name = seg_map[subscriber_id]

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    hits = store.retrieve(query, k=3)
    policy_ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Build prompt and call model with parse + validation retries
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed_6m}\n"
        f"segment: {segment_name}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_ctx}"
    )

    conv = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief_obj = None
    last_err = None
    for _ in range(3):
        raw = llm_client.call_llm(conv)
        try:
            candidate = parser.parse(raw)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(
                    f"subscriber_id mismatch: got {candidate.subscriber_id}, expected {subscriber_id}"
                )
            if candidate.risk_band != risk_band:
                raise ValueError(
                    f"risk_band mismatch: got {candidate.risk_band}, expected {risk_band}"
                )
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(
                    f"policy_source {candidate.policy_source!r} is not a real policy file."
                )
            brief_obj = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            last_err = exc
            conv.append({"role": "assistant", "content": raw})
            # Preserve FACTS and POLICY CONTEXT in the final user message so
            # mock_llm._brief() and hosted models retain full context on retry.
            conv.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {exc}\nPlease correct the JSON output.\n\n{user_msg}",
            })

    if brief_obj is None:
        raise RuntimeError(f"Failed to validate retention brief for {subscriber_id}: {last_err}")

    facts_out = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(churn_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed_6m,
        "segment": segment_name,
    }
    return {
        "facts": facts_out,
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main() -> None:
    priority_df = pd.read_csv(PRIORITY_PATH)
    mock_llm.reset()
    llm_client.reset_stats()

    results = []
    for _, row in priority_df.iterrows():
        sid = row["subscriber_id"]
        exp_prob = float(row["churn_probability"])
        item = build_brief(sid, expected_prob=exp_prob)
        results.append(item)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    print(f"=== RETENTION COPILOT BRIEFS ({len(results)} subscribers) ===")
    bands = pd.Series([r["brief"]["risk_band"] for r in results]).value_counts().to_dict()
    actions = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts().to_dict()
    sources = pd.Series([r["brief"]["policy_source"] for r in results]).value_counts().to_dict()
    print(f"Valid & consistent briefs: {len(results)}/{len(priority_df)}")
    print(f"Risk bands: {bands}")
    print(f"Recommended actions: {actions}")
    print(f"Policy sources: {sources}")
    print(f"Rate-limited calls recovered: {llm_client.STATS['retries_429']}")
    print("\nBriefs summary:")
    for r in results:
        f_ = r["facts"]
        b_ = r["brief"]
        print(
            f"  {f_['subscriber_id']} | prob={f_['churn_probability']:.4f} | band={b_['risk_band']:6s} | "
            f"ten={f_['tenure_months']:2d} | fail={f_['failed_recharges_6m']} | "
            f"src={b_['policy_source']} | action={b_['recommended_action']}"
        )
    print(f"\nWrote {OUT_PATH}.")


if __name__ == "__main__":
    main()
