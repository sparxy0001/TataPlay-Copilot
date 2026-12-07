"""Part B: Churn Prediction You Can Trust.

Builds the modelling table via features.py, performs stratified 60/20/20 splits,
demonstrates target leakage, builds a leak-free ColumnTransformer pipeline,
runs baseline/decision-tree depth sweep, performs 5-fold StratifiedKFold grid
searches for LogisticRegression and RandomForestClassifier, chooses cost-optimal
alert thresholds on the validation set only, evaluates once on the untouched
test set, and persists outputs/churn_model.joblib and outputs/test_scores.csv.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
COST_FN = 1200  # Missed churner
COST_FP = 300   # Needless retention offer


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create the leak-free ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        verbose_feature_names_out=True,
    )


def eval_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return accuracy, precision, recall, and F1 for the positive (churn) class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def find_best_threshold(y_val: pd.Series, probs_val: np.ndarray) -> tuple[float, int, pd.DataFrame]:
    """Sweep thresholds 0.10..0.90 (step 0.05) on validation set and pick lowest cost."""
    rows = []
    for i in range(17):
        thr = round(0.10 + 0.05 * i, 2)
        preds = (probs_val >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        cost = int(COST_FN * fn + COST_FP * fp)
        rows.append({
            "threshold": thr,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "cost_inr": cost,
        })
    curve = pd.DataFrame(rows)
    best_row = curve.loc[curve["cost_inr"].idxmin()]
    return float(best_row["threshold"]), int(best_row["cost_inr"]), curve


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    df = build_features(subs, rech)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    y = df["churned"].astype(int)

    print("=== TASK 1 & 2a: FEATURE TABLE & CLASS BALANCE ===")
    print(f"Total rows: {len(df)}, churners: {int(y.sum())} ({100.0 * y.mean():.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")

    # Task 2b: Stratified 60/20/20 split
    df_temp, df_test = train_test_split(df, test_size=0.2, stratify=y, random_state=42)
    df_train, df_val = train_test_split(
        df_temp, test_size=0.25, stratify=df_temp["churned"], random_state=42
    )
    X_train, y_train = df_train[feature_cols], df_train["churned"].astype(int)
    X_val, y_val = df_val[feature_cols], df_val["churned"].astype(int)
    X_test, y_test = df_test[feature_cols], df_test["churned"].astype(int)

    print("\n=== TASK 2b: STRATIFIED SPLITS ===")
    print(
        f"Split sizes: train={len(df_train)} (churn={int(y_train.sum())}), "
        f"val={len(df_val)} (churn={int(y_val.sum())}), "
        f"test={len(df_test)} (churn={int(y_test.sum())})"
    )

    # Task 2c: Leakage experiment
    print("\n=== TASK 2c: LEAKAGE EXPERIMENT (Validation Set) ===")
    leak_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leak_pipe = Pipeline([
        ("prep", make_preprocessor(leak_num, leak_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leak_pipe.fit(df_train[leak_num + leak_cat], y_train)
    leak_pred = leak_pipe.predict(df_val[leak_num + leak_cat])
    leak_m = eval_metrics(y_val, leak_pred)
    print(f"With leakage:    acc={leak_m['accuracy']:.3f}, f1={leak_m['f1']:.3f}")

    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(X_train, y_train)
    clean_pred = clean_rf_pipe.predict(X_val)
    clean_m = eval_metrics(y_val, clean_pred)
    print(f"Without leakage: acc={clean_m['accuracy']:.3f}, f1={clean_m['f1']:.3f}")

    # Task 3: Preprocessing verification
    print("\n=== TASK 3: PREPROCESSING WITHOUT LEAKAGE ===")
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_tr = prep.fit_transform(X_train)
    X_val_tr = prep.transform(X_val)
    assert np.isnan(X_train_tr).sum() == 0, "NaNs remain in transformed X_train"
    assert np.isnan(X_val_tr).sum() == 0, "NaNs remain in transformed X_val"

    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    num_scaler = prep.named_transformers_["num"].named_steps["scaler"]
    age_idx = NUMERIC_FEATURES.index("age")
    ten_idx = NUMERIC_FEATURES.index("tenure_months")
    print(f"Output columns: {X_train_tr.shape[1]}")
    print(f"Learned median age (train): {num_imputer.statistics_[age_idx]:.1f}")
    print(
        f"Scaler mean tenure_months (train): {num_scaler.mean_[ten_idx]:.2f} "
        f"vs full-data mean: {df['tenure_months'].mean():.2f}"
    )
    print("Confirmed 0 NaNs after transform in train and val (test untouched).")

    # Task 4: Baseline, simple models, and depth sweep
    print("\n=== TASK 4: BASELINES & OVERFITTING (Validation Set) ===")
    maj_pred = np.zeros(len(y_val), dtype=int)
    maj_m = eval_metrics(y_val, maj_pred)
    print(f"Majority baseline: acc={maj_m['accuracy']:.3f}, f1={maj_m['f1']:.3f}")

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_m = eval_metrics(y_val, lr_base.predict(X_val))
    print(
        f"LogisticRegression: acc={lr_m['accuracy']:.3f}, prec={lr_m['precision']:.3f}, "
        f"rec={lr_m['recall']:.3f}, f1={lr_m['f1']:.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    dt_train_acc = accuracy_score(y_train, dt_unres.predict(X_train))
    dt_val_f1 = f1_score(y_val, dt_unres.predict(X_val))
    rf_train_acc = accuracy_score(y_train, clean_rf_pipe.predict(X_train))
    print(f"Unrestricted DecisionTree: train_acc={dt_train_acc:.3f}, val_f1={dt_val_f1:.3f}")
    print(f"Default RandomForest:      train_acc={rf_train_acc:.3f}, val_f1={clean_m['f1']:.3f}")

    print("\nDecision Tree max_depth sweep (1..10):")
    print("depth | train_acc | val_f1")
    for d in range(1, 11):
        dt = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"{d:5d} | {tr_acc:9.3f} | {va_f1:6.3f}")

    # Task 5: Tune with 5-fold StratifiedKFold CV on training rows only
    print("\n=== TASK 5: CROSS-VALIDATED GRID SEARCH (Training Set Only) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_std = float(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_])
    print(f"LR combos=5, fits=25, best_params={lr_grid.best_params_}, mean_f1={lr_grid.best_score_:.3f}, std={lr_std:.3f}")
    for params, mean_s, std_s in zip(
        lr_grid.cv_results_["params"],
        lr_grid.cv_results_["mean_test_score"],
        lr_grid.cv_results_["std_test_score"],
    ):
        print(f"  LR {params}: mean_f1={mean_s:.4f} (std={std_s:.4f})")

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_std = float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_])
    n_rf_combos = len(rf_grid.cv_results_["params"])
    print(
        f"RF combos={n_rf_combos}, fits={n_rf_combos * 5}, best_params={rf_grid.best_params_}, "
        f"mean_f1={rf_grid.best_score_:.3f}, std={rf_std:.3f}"
    )

    # Task 6: Cost-based threshold selection on validation, then evaluate once on test
    print("\n=== TASK 6: THRESHOLD SELECTION (Validation) & FINAL TEST EVALUATION ===")
    lr_best = lr_grid.best_estimator_
    rf_best = rf_grid.best_estimator_

    lr_thr, lr_val_cost, lr_curve = find_best_threshold(y_val, lr_best.predict_proba(X_val)[:, 1])
    rf_thr, rf_val_cost, rf_curve = find_best_threshold(y_val, rf_best.predict_proba(X_val)[:, 1])
    print(f"Validation cost-optimal threshold LR: {lr_thr:.2f} -> val_cost INR {lr_val_cost:,}")
    print(f"Validation cost-optimal threshold RF: {rf_thr:.2f} -> val_cost INR {rf_val_cost:,}")

    # Select model using validation cost ONLY (before touching X_test)
    selected_name = "RandomForest" if rf_val_cost <= lr_val_cost else "LogisticRegression"
    sel_val_cost = rf_val_cost if selected_name == "RandomForest" else lr_val_cost
    print(f"\nSelected model (by lowest validation cost): {selected_name} (val_cost=INR {sel_val_cost:,})")

    # Final untouched test evaluation (transform check happens here)
    assert np.isnan(prep.transform(X_test)).sum() == 0, "NaNs remain in transformed X_test"
    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))
    print(f"Test baseline costs: No Action = INR {no_action_cost:,}, Offer Everybody = INR {offer_all_cost:,}")

    models_eval = [
        ("RandomForest", rf_best, rf_thr, rf_val_cost),
        ("LogisticRegression", lr_best, lr_thr, lr_val_cost),
    ]
    test_results = {}
    for name, est, thr, val_c in models_eval:
        assert np.isnan(est.named_steps["prep"].transform(X_test)).sum() == 0, f"NaNs in {name} X_test transform"
        probs_test = est.predict_proba(X_test)[:, 1]
        preds_test = (probs_test >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds_test).ravel()
        cost_test = int(COST_FN * fn + COST_FP * fp)
        m = eval_metrics(y_test, preds_test)
        test_results[name] = {
            "est": est,
            "thr": thr,
            "val_cost": val_c,
            "probs_test": probs_test,
            "preds_test": preds_test,
            "cost_test": cost_test,
            **m,
        }
        print(
            f"Test {name} (thr={thr:.2f}): TN={tn}, FP={fp}, FN={fn}, TP={tp}, "
            f"prec={m['precision']:.3f}, rec={m['recall']:.3f}, f1={m['f1']:.3f}, cost=INR {cost_test:,}"
        )

    sel = test_results[selected_name]
    print(
        f"Test bars check: cost {sel['cost_test']:,} <= {int(0.60 * no_action_cost):,} ({100.0 * sel['cost_test'] / no_action_cost:.1f}%), "
        f"recall {sel['recall']:.3f} >= 0.55, f1 {sel['f1']:.3f} >= 0.50"
    )
    assert sel["cost_test"] <= 0.60 * no_action_cost, "Cost bar failed!"
    assert sel["recall"] >= 0.55, "Recall bar failed!"
    assert sel["f1"] >= 0.50, "F1 bar failed!"

    # Task 7: Explain, persist, reload, and write test_scores.csv
    print("\n=== TASK 7: EXPLAIN, PERSIST & SCORE ===")
    rf_feat_names = rf_best.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=rf_feat_names)
    print("Top 5 Random Forest features:")
    for fname, imp in rf_importances.sort_values(ascending=False).head(5).items():
        print(f"  {fname}: {imp:.4f}")

    lr_feat_names = lr_best.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(lr_best.named_steps["clf"].coef_[0], index=lr_feat_names)
    print("Key Logistic Regression coefficients:")
    for key in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__hours_watched_per_week", "cat__auto_renew_No"]:
        if key in lr_coefs.index:
            print(f"  {key}: {lr_coefs[key]:+.4f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(sel["est"], model_path)
    reloaded = joblib.load(model_path)
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(sel["probs_test"], reloaded_probs, atol=1e-12), "Reloaded model predictions differ!"
    print(f"Saved {model_path} and verified reloaded predictions match exactly (max diff={np.max(np.abs(sel['probs_test'] - reloaded_probs)):.1e}).")

    scores_df = pd.DataFrame({
        "subscriber_id": df_test["subscriber_id"].values,
        "churn_probability": np.round(sel["probs_test"], 6),
        "churned": y_test.values,
    })
    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()
