"""Part C: Segments, Spend Model, and Revenue at Risk.

Performs K-means clustering (K=2..8, selecting K=4), profiles and names
segments, verifies manual centroid assignment against kmeans.predict, analyses
feature collinearity, trains LinearRegression / Ridge / Lasso spend models,
runs the coefficient-stability experiment, and produces outputs/segments.csv
and outputs/retention_priority.csv.
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CORR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def assign_segment_names(profile: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Assign business names and recommended actions dynamically from cluster profiles."""
    remaining = set(profile.index.tolist())
    mapping: dict[int, tuple[str, str]] = {}

    # Highest mean monthly recharge -> Premium
    prem_id = int(profile.loc[list(remaining), "monthly_recharge_inr"].idxmax())
    mapping[prem_id] = ("Premium", "Proactive VIP support and exclusive HD/sports add-on previews")
    remaining.remove(prem_id)

    # Highest churn rate among remaining -> At-Risk
    risk_id = int(profile.loc[list(remaining), "churned"].idxmax())
    mapping[risk_id] = ("At-Risk", "Prioritise outbound retention calls, auto-renew setup, and targeted offers")
    remaining.remove(risk_id)

    # Remaining two: distinguish higher-tenure/usage Core vs lower-spend Budget
    rem_list = sorted(remaining)
    if profile.loc[rem_list[0], "monthly_recharge_inr"] >= profile.loc[rem_list[1], "monthly_recharge_inr"]:
        core_id, budget_id = rem_list[0], rem_list[1]
    else:
        core_id, budget_id = rem_list[1], rem_list[0]

    mapping[core_id] = ("Loyal Family", "Reward loyalty with annual bundle discounts and occasional pack trials")
    mapping[budget_id] = ("Budget", "Keep affordable base pricing and offer low-cost regional add-on packs")
    return mapping


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

    # Task 1: K-means K=2..8
    print("=== TASK 1: K-MEANS EVALUATION (K=2..8) ===")
    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[CLUSTER_COLS])

    km_models = {}
    print("K | inertia  | silhouette")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_km)
        sil = silhouette_score(X_km, labels)
        km_models[k] = (km, labels)
        print(f"{k} | {km.inertia_:8.1f} | {sil:.3f}")

    chosen_k = 4
    km4, labels4 = km_models[chosen_k]
    subs_seg = subs.copy()
    subs_seg["segment_id"] = labels4

    # Task 2: Profile, name, and manual assignment
    print(f"\n=== TASK 2: SEGMENT PROFILES (K={chosen_k}) ===")
    profile = subs_seg.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        tenure_months=("tenure_months", "mean"),
        hours_watched_per_week=("hours_watched_per_week", "mean"),
        monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churned=("churned", "mean"),
    )
    name_map = assign_segment_names(profile)
    profile["segment_name"] = [name_map[i][0] for i in profile.index]
    profile["recommended_action"] = [name_map[i][1] for i in profile.index]
    print(profile.round(3).to_string())

    subs_seg["segment_name"] = subs_seg["segment_id"].map(lambda x: name_map[x][0])
    seg_out = subs_seg[["subscriber_id", "segment_id", "segment_name"]]
    seg_path = os.path.join(OUT_DIR, "segments.csv")
    seg_out.to_csv(seg_path, index=False)
    print(f"Wrote {seg_path} ({len(seg_out)} rows).")

    # Manual centroid assignment for (tenure=4, hours=15, monthly_recharge=520)
    new_sub = np.array([[4.0, 15.0, 520.0]])
    new_sub_df = pd.DataFrame(new_sub, columns=CLUSTER_COLS)
    z_manual = (new_sub[0] - scaler_km.mean_) / scaler_km.scale_
    z_sklearn = scaler_km.transform(new_sub_df)[0]
    assert np.allclose(z_manual, z_sklearn)

    print("\nManual assignment for (tenure=4, hours=15, monthly_recharge=520):")
    print(f"Scaler mean:  {np.round(scaler_km.mean_, 4).tolist()}")
    print(f"Scaler scale: {np.round(scaler_km.scale_, 4).tolist()}")
    print(f"Standardised point: {np.round(z_manual, 4).tolist()}")
    dists = {}
    for cid in range(chosen_k):
        c_vec = km4.cluster_centers_[cid]
        d = float(np.sqrt(np.sum((c_vec - z_manual) ** 2)))
        dists[cid] = d
        print(f"  Distance to segment {cid} ({name_map[cid][0]}): {d:.4f} (centroid={np.round(c_vec, 4).tolist()})")
    manual_cid = min(dists, key=dists.get)
    pred_cid = int(km4.predict(z_sklearn.reshape(1, -1))[0])
    assert manual_cid == pred_cid, f"Manual {manual_cid} != kmeans.predict {pred_cid}"
    print(f"Nearest centroid: {manual_cid} ({name_map[manual_cid][0]}), matches kmeans.predict={pred_cid}.")

    # Task 3: Collinearity and spend models
    print("\n=== TASK 3a: CORRELATION MATRIX ===")
    corr = subs[CORR_COLS].corr()
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i in range(len(CORR_COLS)):
        for j in range(i + 1, len(CORR_COLS)):
            c1, c2 = CORR_COLS[i], CORR_COLS[j]
            val = float(corr.loc[c1, c2])
            if abs(val) > 0.9:
                print(f"  {c1} -- {c2}: {val:.3f}")

    print("\n=== TASK 3b & 3c: SPEND MODELS (churned == 0) ===")
    non_churn = subs.loc[subs["churned"] == 0].copy()
    X_sp = non_churn[SPEND_FEATURES]
    y_sp = non_churn["next_cycle_recharge_inr"].astype(float)
    X_sp_tr, X_sp_te, y_sp_tr, y_sp_te = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
    print(f"Spend split: train={len(X_sp_tr)}, test={len(X_sp_te)}")

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr_cv_r2 = float(cross_val_score(lr_pipe, X_sp_tr, y_sp_tr, cv=5, scoring="r2").mean())
    lr_pipe.fit(X_sp_tr, y_sp_tr)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    ridge_grid.fit(X_sp_tr, y_sp_tr)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    lasso_grid.fit(X_sp_tr, y_sp_tr)

    models_sp = [
        ("LinearRegression", "-", lr_cv_r2, lr_pipe),
        ("Ridge", ridge_grid.best_params_["model__alpha"], ridge_grid.best_score_, ridge_grid.best_estimator_),
        ("Lasso", lasso_grid.best_params_["model__alpha"], lasso_grid.best_score_, lasso_grid.best_estimator_),
    ]
    for mname, best_a, cv_r2, est in models_sp:
        preds = est.predict(X_sp_te)
        r2 = r2_score(y_sp_te, preds)
        mae = mean_absolute_error(y_sp_te, preds)
        rmse = root_mean_squared_error(y_sp_te, preds)
        print(f"  {mname:16s} | alpha={str(best_a):5s} | CV_R2={cv_r2:.5f} | Test_R2={r2:.5f} | MAE={mae:.2f} | RMSE={rmse:.2f}")

    lasso_coefs = pd.Series(lasso_grid.best_estimator_.named_steps["model"].coef_, index=SPEND_FEATURES)
    print("Lasso coefficients:")
    for feat, coef in lasso_coefs.items():
        print(f"  {feat:24s}: {coef:+.4f}")
    zero_feats = lasso_coefs.index[lasso_coefs == 0.0].tolist()
    print(f"Lasso zeroed features: {zero_feats}")

    # Task 3d: Stability experiment
    print("\n=== TASK 3d: COEFFICIENT STABILITY (hours_watched_per_week) ===")
    lr_hw, ridge_hw = [], []
    hw_idx = SPEND_FEATURES.index("hours_watched_per_week")
    for k in range(5):
        X_sub = X_sp_tr.sample(frac=0.8, random_state=k)
        y_sub = y_sp_tr.loc[X_sub.index]

        p_lr = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        p_lr.fit(X_sub, y_sub)
        lr_hw.append(float(p_lr.named_steps["model"].coef_[hw_idx]))

        p_ri = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        p_ri.fit(X_sub, y_sub)
        ridge_hw.append(float(p_ri.named_steps["model"].coef_[hw_idx]))

    print(f"LinearRegression coefs (k=0..4): {[round(x, 3) for x in lr_hw]}")
    print(f"  std(ddof=0)={np.std(lr_hw, ddof=0):.4f}, std(ddof=1)={np.std(lr_hw, ddof=1):.4f}")
    print(f"Ridge(alpha=30) coefs  (k=0..4): {[round(x, 3) for x in ridge_hw]}")
    print(f"  std(ddof=0)={np.std(ridge_hw, ddof=0):.4f}, std(ddof=1)={np.std(ridge_hw, ddof=1):.4f}")

    # Task 4: Revenue at risk
    print("\n=== TASK 4: REVENUE AT RISK (Top 15 Test Subscribers) ===")
    ridge_best = ridge_grid.best_estimator_
    test_full = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
    test_full = test_full.merge(seg_out[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    test_full["predicted_next_recharge_inr"] = np.round(ridge_best.predict(test_full[SPEND_FEATURES]), 2)
    test_full["revenue_at_risk_inr"] = np.round(
        test_full["churn_probability"] * test_full["predicted_next_recharge_inr"], 2
    )

    priority = (
        test_full.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
        .reset_index(drop=True)
    )
    prio_path = os.path.join(OUT_DIR, "retention_priority.csv")
    priority.to_csv(prio_path, index=False)

    total_rar = float(priority["revenue_at_risk_inr"].sum())
    n_churned_top15 = int(priority["churned"].sum())
    print(priority.to_string(index=False))
    print(f"Top 15 sum revenue_at_risk_inr: INR {total_rar:,.2f}")
    print(f"Churned among top 15: {n_churned_top15} of 15")
    assert n_churned_top15 >= 9, f"Expected at least 9 churned in top 15, got {n_churned_top15}"
    print(f"Wrote {prio_path} ({len(priority)} rows).")


if __name__ == "__main__":
    main()
