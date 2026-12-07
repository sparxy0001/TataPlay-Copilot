# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data, machine learning, and language-model pipeline built on synthetic subscriber, recharge, ticket, and policy data (all monetary values in INR):

- **Part A (`part_a.py`, `sql/queries.sql`)**: Audits raw CSV exports, cleans `subscribers.csv` and `recharges.csv` without imputing missing values, stores all three clean tables in SQLite (`data/tataplay.db`), and executes four analytical SQL queries.
- **Part B (`features.py`, `part_b.py`)**: Engineers snapshot-safe recharge features, demonstrates target leakage, trains leak-free scikit-learn pipelines on a stratified 60/20/20 split, tunes `LogisticRegression` and `RandomForestClassifier` with 5-fold stratified CV, selects cost-optimal thresholds on validation only, evaluates once on the test set, and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C (`part_c.py`)**: Clusters all 2,400 subscribers with K-means (`K=2..8`, choosing `K=4`), verifies manual centroid assignment, analyses feature collinearity, fits Linear/Ridge/Lasso spend models with coefficient-stability checks, and ranks the top 15 test subscribers by revenue at risk in `outputs/retention_priority.csv`.
- **Part D (`llm_client.py`, `rag.py`, `part_d.py`, `copilot.py`)**: Implements a retry-capable OpenRouter-compatible client over `mock_llm.py` (with an `LLM_MODE=live` environment switch), compares weak/zero-shot/few-shot LangChain ticket classifiers, runs Pydantic-validated ticket extraction with self-correction retries and `manual_review` fallback, calibrates and evaluates a ChromaDB (`all-MiniLM-L6-v2`) policy RAG assistant, and generates validated retention briefs for all 15 priority subscribers in `outputs/retention_briefs.jsonl`.

## Reproduce

Reference environment: **Python 3.11.9**, `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, `joblib==1.6.0`.

Run the following commands in order from the repository root (PowerShell on Windows; on Linux/macOS replace `.\venv\Scripts\python.exe` with `./venv/bin/python` and activation with `source venv/bin/activate`):

1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `.\venv\Scripts\python.exe generate_data.py`
5. `.\venv\Scripts\python.exe part_a.py`
6. `.\venv\Scripts\python.exe part_b.py`
7. `.\venv\Scripts\python.exe part_c.py`
8. `.\venv\Scripts\python.exe part_d.py`
9. `.\venv\Scripts\python.exe copilot.py`

*(Note: `part_d.py` and `copilot.py` use `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`, which requires a one-time ~90 MB download on first run and runs from the local Hugging Face cache afterwards.)*

## Part A

### 1. Data Generation & Setup

- `generate_data.py` and `mock_llm.py` are committed unmodified.
- `generate_data.py` produced: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

### 2. Raw Data Audit

**`data/raw/subscribers.csv`** — shape `(2415, 17)`:

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `subscriber_id` | str | 0 | 0.00% |
| `city` | str | 0 | 0.00% |
| `plan_id` | str | 0 | 0.00% |
| `tenure_months` | int64 | 0 | 0.00% |
| `age` | float64 | 99 | 4.10% |
| `payment_mode` | str | 116 | 4.80% |
| `auto_renew` | str | 0 | 0.00% |
| `add_on_count` | int64 | 0 | 0.00% |
| `monthly_recharge_inr` | int64 | 0 | 0.00% |
| `hours_watched_per_week` | float64 | 0 | 0.00% |
| `hd_hours_per_week` | float64 | 0 | 0.00% |
| `sports_hours_per_week` | float64 | 0 | 0.00% |
| `channels_watched` | int64 | 0 | 0.00% |
| `support_calls_90d` | int64 | 0 | 0.00% |
| `closure_request_logged` | str | 0 | 0.00% |
| `next_cycle_recharge_inr` | float64 | 516 | 21.37% |
| `churned` | int64 | 0 | 0.00% |

- Key `subscribers.csv` audit figures: **2,415** rows, **15** exact duplicate rows, **2,400** distinct `subscriber_id`, **99** blank `age`, **6** `age` values outside 10–100, **116** blank `payment_mode`, **22** distinct raw `city` spellings, **6** distinct raw `auto_renew` spellings, **516** blank `next_cycle_recharge_inr`.

**`data/raw/recharges.csv`** — shape `(13055, 6)`:

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `recharge_id` | str | 0 | 0.00% |
| `subscriber_id` | str | 0 | 0.00% |
| `recharge_date` | str | 0 | 0.00% |
| `amount_inr` | str | 0 | 0.00% |
| `status` | str | 0 | 0.00% |
| `channel` | str | 0 | 0.00% |

- Key `recharges.csv` audit figures: **13,055** rows, **60** exact duplicate rows, **12,995** distinct `recharge_id`, **366** `amount_inr` values that are not plain numbers, **6** distinct raw `status` spellings, **10** orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 3. Cleaning Rules & Counts

No missing values were imputed in Part A; imputation is deferred to the Part B `ColumnTransformer` after the train/validation/test split so that validation and test statistics can never leak into training imputation.

**`subscribers.csv` cleaning**:
- Drop exact duplicate rows (`drop_duplicates()`): removed **15** rows (**2,400** remain).
- Standardise `city` (strip whitespace, case-insensitive mapping `Bangalore->Bengaluru`, `Bombay->Mumbai`, `Madras->Chennai`, `Calcutta->Kolkata`, `New Delhi->Delhi`, `Hyd->Hyderabad`, plus title-casing): changed **892** values. City distribution: **Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156**.
- Standardise `auto_renew` (`yes/y->Yes`, `no/n->No`): changed **695** values. Counts: **No 1,355**, **Yes 1,045**.
- Set `age < 10` or `age > 100` to `NaN`: changed **6** values. Remaining missing values: **104** `age`, **114** `payment_mode`.
- Churned subscribers: **514** of 2,400 (**21.42%**).

**`recharges.csv` cleaning**:
- Drop exact duplicate rows: removed **60** rows; drop orphan `subscriber_id` rows not in cleaned `subscribers`: removed **10** rows (**12,985** remain).
- Lower-case `status` (trimmed): changed **5,099** values. Final status counts: **success 11,442**, **failed 1,422**, **pending 121**.
- Convert `amount_inr` to numeric; replace non-numeric strings (e.g., `INR 498`) with the subscriber's `monthly_recharge_inr`: rebuilt **364** values.
- Parse `recharge_date` as `YYYY-MM-DD` date strings.
- Total successful recharge amount: **INR 6,457,573**.
- Saved `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and `data/clean/plans.csv` (copied unchanged), and loaded all three into `data/tataplay.db`.

### 4. SQLite Queries (`sql/queries.sql`)

**Q1 — Revenue by plan (successful recharges only)**:

| `plan_name` | `total_revenue_inr` | `avg_recharge_inr` | `distinct_subscribers` |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

- Pandas `groupby` verification on the top row (`Premium`): `total_revenue_inr = 1,471,199`, `avg_recharge_inr = 860.35`, `distinct_subscribers = 339` (exact match).

**Q2 — Subscribers who never successfully recharged**:
- Result: **76** subscribers, of whom **68** have `tenure_months = 0`.
- Why an `INNER JOIN` would hide them: An `INNER JOIN` discards any subscriber row that has no matching row in `recharges` with `status = 'success'`, silently dropping all 76 zero-success subscribers from the output. A `LEFT JOIN` filtered on `r.recharge_id IS NULL` preserves every subscriber first and explicitly isolates the unmatched accounts.

**Q3 — Ranking within a city**:
- Subscribers with `RANK() = 1` per city: **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4** (`ROW_NUMBER() = 1` is **1** per city).
- First four rows for **Kolkata**:

| `subscriber_id` | `city` | `total_spend` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| --- | --- | ---: | ---: | ---: | ---: |
| `TP00074` | Kolkata | 6,876 | 1 | 1 | 1 |
| `TP00917` | Kolkata | 6,876 | 1 | 1 | 2 |
| `TP00143` | Kolkata | 6,582 | 3 | 2 | 3 |
| `TP01355` | Kolkata | 6,582 | 3 | 2 | 4 |

- Which function to use for "the top spender per city": Use **`RANK()`** (or `DENSE_RANK()`, which gives the same `= 1` set) because when two subscribers tie for the highest spend—such as `TP00074` and `TP00917` in Kolkata—`ROW_NUMBER()` breaks the tie arbitrarily and omits one co-top spender, whereas `RANK()` retains all tied top spenders (and `DENSE_RANK()` differs only from rank 2 onwards).

**Q4 — Running total for `TP00010`**:
- **5** rows (`R000053`, `R000055`, `R000056`, `R000057`, `R000058` from `2025-10-15` to `2026-03-13`, each INR 498), with `running_total` stepping `498 -> 996 -> 1,494 -> 1,992 -> 2,490` (ending at **2,490**).

## Part B

### 1. Problem Framing

| Framing Question | Answer |
| --- | --- |
| What decision does the prediction drive? | Which subscribers to target with proactive retention outreach before April 2026 renewal |
| Who acts and what do they do differently? | The retention desk calls or triggers policy-eligible offers (setup call, discount, or free add-on) for flagged subscribers instead of taking no action |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Target type | Binary category (`0` / `1`) |
| Cost of wrong predictions | False negative (missed churner): **INR 1,200** lost revenue; False positive (needless offer to a stayer): **INR 300** offer cost |

- Class balance: **514** churners out of **2,400** subscribers (**21.42%**).

### 2. Features, Stratified Split & Leakage Experiment

- Engineered recharge features via shared `features.py` (`build_features`) as of `2026-03-31`: `n_success_6m`, `n_failed_6m`, and `recency_days` (`recency_days` is missing for **76** subscribers). Total non-leaky features: **12 numeric** (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and **4 categorical** (`city`, `plan_id`, `payment_mode`, `auto_renew`).
- Stratified split (`train_test_split`, `random_state=42`):
  - **Train**: **1,440** rows (**308** churners) — used to fit all imputers, scalers, encoders, and models, and to run 5-fold CV grid search.
  - **Validation**: **480** rows (**103** churners) — used to compare baselines, check overfitting, tune the decision threshold by cost, and choose the final model.
  - **Test**: **480** rows (**103** churners) — locked away during all training, preprocessing, CV, and threshold tuning, and evaluated exactly once at the end to give an unbiased production estimate.
- **Leakage columns**: `closure_request_logged` (recorded while the subscriber is leaving in the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes).
- **Leakage experiment (`RandomForestClassifier(n_estimators=100, random_state=42)` on validation set)**:
  - With leakage columns: accuracy = **0.983**, churn-class F1 = **0.961**
  - Without leakage columns: accuracy = **0.823**, churn-class F1 = **0.514**
  - Why the leaky score cannot be shipped: In live prediction before April 2026, neither a future closure request nor next month's recharge amount exists yet, so those columns would be absent or blank at inference time. Shipping the leaky model would collapse in production while hiding true predictive performance during development.

### 3. Preprocessing Without Leakage

- Built one `ColumnTransformer` (numeric: `SimpleImputer(strategy="median")` + `StandardScaler`; categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`) fit on **training rows only**:
  - Output columns: **31**
  - Learned median `age`: **38.0**
  - Scaler mean `tenure_months` (train): **22.65** vs full-data mean: **22.46** — they differ because the scaler was fit strictly on the 1,440 training rows rather than all 2,400 rows, preventing validation and test distribution information from leaking into feature scaling.
  - Verified in code: **0** missing values remain after `transform` in train and validation (`X_test` remains untouched until final test evaluation, where its transformed output is also asserted to have **0** missing values).

### 4. Baselines, Simple Models & Overfitting (Validation Set)

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline (always stays) | — | 0.785 | 0.000 | 0.000 | 0.000 |
| `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier` | 1.000 | — | — | — | 0.459 |
| Default `RandomForestClassifier(n_estimators=100)` | 1.000 | — | — | — | 0.514 |

**Decision Tree `max_depth` sweep (1 to 10)**:

| `max_depth` | Train Accuracy | Val Churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

- The widening gap between rising training accuracy (`0.815 -> 0.957`) and falling validation F1 after depth 6 (`0.545 -> 0.440`) shows classic overfitting as tree complexity grows. A greedy decision tree keeps splitting on small noisy pockets of the training sample until leaves memorise training quirks rather than generalisable churn patterns.

### 5. Cross-Validated Grid Search (Training Set Only, 5-fold `StratifiedKFold`, `random_state=42`)

| Model | Grid Combinations | Total Fits | Best Parameters | Mean CV F1 | CV F1 Std |
| --- | ---: | ---: | --- | ---: | ---: |
| Logistic Regression | 5 | 25 | `C=100` | 0.507 | 0.035 |
| Random Forest | 45 | 225 | `max_depth=8, max_features=5, n_estimators=100` | 0.439 | 0.061 |

- **Fold consistency**: Logistic Regression is noticeably more consistent across folds (`std = 0.035` vs `0.061` for Random Forest, and all `C >= 0.1` lie within `0.008` of the best CV F1). Lower variance across folds matters because it signals that performance is less sensitive to which subset of subscribers lands in each fold.

### 6. Cost-Based Threshold Selection & Final Test Evaluation

- Swept validation probability thresholds `0.10..0.90` (step `0.05`) using `cost = 1,200 * FN + 300 * FP`:
  - **Random Forest**: validation-optimal threshold = **0.30** -> validation cost = **INR 53,100**
  - **Logistic Regression**: validation-optimal threshold = **0.20** -> validation cost = **INR 56,400**
- **Untouched Test Set Results (480 subscribers, 103 churners)**:

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No action | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| **Random Forest (Selected)** | **0.30** | **310** | **67** | **29** | **74** | **0.525** | **0.718** | **0.607** | **54,900** |
| Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Model selection & justification**: Random Forest was selected strictly using the lower validation cost (**INR 53,100** vs **INR 56,400** for Logistic Regression), before seeing any test-set numbers. On the test set it achieves **44.4%** of the no-action cost (**INR 54,900** <= INR 74,160 bar), recall **0.718** (>= 0.55 bar), and F1 **0.607** (>= 0.50 bar), saving INR 68,700 compared with no action. While Logistic Regression is easier to explain to the retention desk via direct additive log-odds weights and achieves lower cost on this specific test split, Random Forest captures non-linear interactions (such as frequent support calls combined with manual renewal) that yielded lower validation cost; we mitigate reduced transparency by surfacing the Random Forest feature importances alongside linear directional drivers.

### 7. Feature Explanations, Persistence & Leak-Free Guarantee

- **Top 5 Random Forest features (`feature_importances_`)**:
  1. `num__support_calls_90d` (**0.1961**): Repeated recent support calls are the strongest churn signal, indicating unresolved service or billing friction.
  2. `num__recency_days` (**0.0906**): Longer gaps since the last successful recharge signal declining engagement or stalled payments.
  3. `num__tenure_months` (**0.0818**): Longer-tenured subscribers have established viewing habits and churn less often.
  4. `num__n_success_6m` (**0.0786**): More successful recent cycles reflect regular payment continuity.
  5. `num__hd_hours_per_week` (**0.0668**): Higher HD viewing hours reflect deeper product stickiness.
- **Logistic Regression coefficient signs**:
  - `num__support_calls_90d` (**+1.0747**): More support calls sharply increase churn odds.
  - `num__tenure_months` (**-0.5112**): Longer tenure reduces churn odds.
  - `num__n_failed_6m` (**+0.2111**): Failed recharges raise involuntary and voluntary churn risk.
  - `cat__auto_renew_No` (**+0.2890**): Subscribers without auto-renew are substantially more likely to lapse.
  - `num__hours_watched_per_week` (**-0.0431**): Higher weekly watch time modestly lowers churn risk.
- **Persistence & leak-free order**: Saved the selected Random Forest pipeline to `outputs/churn_model.joblib`, reloaded it, and confirmed `0.0e+00` maximum probability difference on all 480 test rows; wrote `outputs/test_scores.csv` (480 rows). **No imputer, scaler, encoder, or threshold search ever saw test rows**: sets were used strictly in the order `Train (1,440)` for fitting preprocessing and 5-fold CV -> `Validation (480)` for threshold selection and model choice -> `Test (480)` evaluated once at the end.

## Part C

### 1. K-Means Clustering (`K=2..8`)

| `K` | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Choice of `K=4`**: Inertia drops sharply from `K=2 -> 3` (-915.2) and `K=3 -> 4` (-619.1) before flattening from `K=4 -> 5` (-412.8) and beyond, placing a clear elbow at `K=4` with competitive silhouette (`0.340`) and four actionable business segments. `K=8` always has lower inertia than `K=2` because adding centroids monotonically reduces within-cluster squared distances (reaching 0 when `K=N`), while `K=2` achieves the highest silhouette (`0.420`) simply by splitting high-spend/long-tenure users from low-spend/short-tenure users; therefore neither minimum inertia nor maximum silhouette alone picks the right operational `K`.

### 2. Segment Profiles (`K=4`) & Manual Centroid Assignment

*(Note: `segment_id` numbers `0..3` are unordered cluster labels; `churned` is used solely for post-hoc profiling and never as a clustering input.)*

| `segment_id` | `segment_name` | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Recharge (INR) | Churn Rate | Recommended Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Budget | 593 | 23.58 | 7.08 | 301.33 | 22.4% | Keep affordable base pricing and offer low-cost regional add-on packs |
| 1 | Loyal Family | 543 | 34.16 | 22.24 | 559.73 | 13.4% | Reward loyalty with annual bundle discounts and occasional pack trials |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.6% | Proactive VIP support and exclusive HD/sports add-on previews |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.8% | Prioritise outbound retention calls, auto-renew setup, and targeted offers |

- Saved all 2,400 assignments to `outputs/segments.csv`.
- **Manual centroid assignment** for new subscriber `(tenure_months=4, hours_watched_per_week=15, monthly_recharge_inr=520)`:
  - Fitted scaler mean = `[22.4600, 18.3592, 557.3012]`, scale = `[15.3034, 10.4135, 261.0459]`
  - Standardised point `z = [-1.2063, -0.3226, -0.1429]`
  - Euclidean distance to each centroid:
    - Segment 0 (`Budget`): **1.7083**
    - Segment 1 (`Loyal Family`): **2.0937**
    - Segment 2 (`Premium`): **3.1170**
    - Segment 3 (`At-Risk`): **0.1529**
  - Nearest centroid by hand = **Segment 3 (`At-Risk`)**, confirming exact agreement with `kmeans.predict` (`3`).

### 3. Collinearity, Spend Models & Coefficient Stability

**Viewing-feature correlation matrix** (`n=2,400`):

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| --- | ---: | ---: | ---: | ---: |
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

- Pairs with `|r| > 0.9`: `hours_watched_per_week`–`hd_hours_per_week` (**0.979**), `hours_watched_per_week`–`sports_hours_per_week` (**0.947**), `hours_watched_per_week`–`channels_watched` (**0.938**), `hd_hours_per_week`–`sports_hours_per_week` (**0.927**), `hd_hours_per_week`–`channels_watched` (**0.921**). (`sports_hours_per_week`–`channels_watched` = 0.891 is below 0.9.)

**Spend models (`churned = 0`, 1,508 train / 378 test)**:

| Pipeline | Best `alpha` | 5-Fold CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LinearRegression` | — | 0.99411 | 0.99300 | 20.16 | 24.70 |
| `Ridge` | 0.01 | 0.99411 | 0.99300 | 20.16 | 24.70 |
| `Lasso(max_iter=10000)` | 0.1 | 0.99412 | 0.99303 | 20.11 | 24.65 |

- **Lasso zeroed features**: `tenure_months` (`0.0000`), `hours_watched_per_week` (`0.0000`), and `channels_watched` (`0.0000`), while retaining `monthly_recharge_inr` (`+269.60`), `hd_hours_per_week` (`+30.98`), `sports_hours_per_week` (`+23.87`), and `support_calls_90d` (`-0.93`). Because `hours_watched_per_week` and `channels_watched` share >0.92 correlation with `hd_hours_per_week` and `sports_hours_per_week`, L1 regularisation keeps the features carrying the direct spend signal and shrinks the redundant collinear proxies to exactly zero.
- **Coefficient stability across 5 random 80% subsamples (`hours_watched_per_week`)**:
  - `LinearRegression`: coefficients `[-5.731, -1.712, -4.839, -7.736, -4.733]`, population std (`ddof=0`) = **1.9451** (sample std `ddof=1` = **2.1747**).
  - `Ridge(alpha=30)`: coefficients `[13.260, 15.554, 13.581, 13.024, 13.786]`, population std (`ddof=0`) = **0.8955** (sample std `ddof=1` = **1.0012**).
  - Under strong collinearity, unregularised OLS coefficients can swing wildly—and even flip sign negatively—across small data perturbations, so individual OLS weights should not be trusted causally without regularisation or feature pruning.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

- Scored all 480 test subscribers with the best Ridge pipeline (`alpha=0.01`) and ranked by `revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`.
- Top 15 total revenue at risk: **INR 8,716.53**.
- Actual churners among top 15: **12 of 15** (80.0% vs 21.42% base rate, exceeding the >= 9 bar).
- *Note: Because this priority list is constructed from test-set subscribers whose April 2026 outcome is already known, it illustrates the ranking method rather than serving as a forward-looking evaluation.*

## Part D

### 1. Reliable Chat Client (`llm_client.py`)

- `call_llm(messages, temperature=0.0, max_tokens=300)` targets `mock_llm.post` by default with `model="openai/gpt-4o-mini"` and `Authorization: Bearer <token>` / `Content-Type: application/json` headers, retries only HTTP `429` up to 3 times (`BASE_DELAY * 2**n`, `BASE_DELAY=0.05`), raises immediately on `400`/`401`/`404`, and logs truncation when `finish_reason == "length"`.
- **Live endpoint configuration**: Setting `LLM_MODE=live` and `OPENROUTER_API_KEY=<your-key>` in the environment switches `call_llm` to `requests.post` against the OpenRouter URL without any code edits or committed keys.
- **Client demonstrations (after `mock_llm.reset()` before each)**:
  - **(a)** Missing `Authorization` header -> HTTP **401** raised immediately (`retries_429 = 0`); wrong URL -> HTTP **404** raised immediately (`retries_429 = 0`).
  - **(b)** `max_tokens=3` -> returned truncated text `'I am'` with `finish_reason = 'length'`.
  - **(c)** Statelessness: `"What is my name?"` alone -> `"I do not know your name."`; with prior `"My name is Asha."` user/assistant turn in `messages` -> `"Your name is Asha."`.
  - **(d)** 30 sequential calls triggered **3** `429` responses, all recovered via retry using **33** total calls to `post`.

### 2. Prompt Design & Few-Shot Classification (`outputs/ticket_classification.csv`)

| Prompt | Valid Labels (of 146) | Correct (of 146) | Accuracy | Recovered 429s |
| --- | ---: | ---: | ---: | ---: |
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot | 146 | 123 | 84.25% | 18 |
| Few-Shot (13 examples in `Ticket:/Label:` format) | 146 | 142 | 97.26% | 18 |

- **4 tickets still misclassified by few-shot**:
  - `T0041` (`true=plan_change`, `pred=billing`): *"Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan."*
  - `T0094` (`true=cancellation`, `pred=signal`): *"I want to cancel my subscription because the picture keeps freezing."*
  - `T0110` (`true=signal`, `pred=cancellation`): *"Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night."*
  - `T0136` (`true=signal`, `pred=cancellation`): *"Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help."*
- **Common pattern & fix**: All four tickets mention **two intents** (either a primary request paired with background context, or explicit negation such as `"do not want to cancel"`). In a real LLM pipeline, adding targeted few-shot examples with negation/multi-intent clauses and instructing the model to classify by the subscriber's primary requested action (ignoring negated or past-tense topics)—or allowing a multi-label/primary-intent schema—would resolve these errors.
- **Chain-of-thought trade-off**: Chain-of-thought prompting is worth its extra completion tokens on multi-step reasoning, arithmetic, or subtle policy-eligibility disputes where intermediate justification improves accuracy. It is unnecessary for single-label ticket triage here because short zero/few-shot prompts already achieve 97.26% accuracy while keeping latency and token cost minimal.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)

- **Pydantic `TicketRecord` hand-made demos**:
  - `urgency="3"` -> coerced to integer `3` (`int`).
  - `urgency=9` -> `ValidationError` on field `('urgency',)` with type `less_than_equal`.
  - `category="refund"` -> `ValidationError` on field `('category',)` with type `literal_error`.
- **150-ticket extraction run**:
  - Valid on 1st attempt: **118**
  - Valid after 1 validation retry: **28**
  - `manual_review` after exhausting 2 retries: **4** (the four `"..."` unreadable tickets)
  - First-attempt failures (**32** total): **16** invalid JSON (**12** wrapped in chatty prose + **4** unreadable `"..."` tickets) and **16** valid JSON violating the schema (**6** with `urgency = 7` + **10** with invalid category `'Billing Issue'`).
  - Rate-limited responses recovered: **23** (across 209 total calls).
  - Among the **146** valid extracted records: **31** have `wants_refund = true` and **75** have `subscriber_id = null`.
- **Production handling of `manual_review`**: Tickets routed to `manual_review` should be placed in a human support-agent triage queue with the original ticket text, subscriber metadata (if any), and logged validation error so an agent can handle or request clarification from the subscriber without blocking automated processing of valid tickets.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)

- **Chunking & embedding setup**: `chunk_text(size=400, overlap=60)` produced **13** chunks (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2). Stored in in-memory ChromaDB with `hnsw:space="cosine"` using `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`.
- **Retrieval evaluation (16 questions in `policy_eval.csv`)**:
  - Answerable (12): Top-3 file hits = **12 / 12**, Top-1 file hits = **12 / 12**, Keyword baseline Top-1 = **9 / 12**.
  - Answerable Top-1 cosine similarity: **0.3340 to 0.6366** (mean **0.5135**).
  - Unanswerable (4) Top-1 cosine similarities: **0.0694** (cricket), **-0.0466** (recipe), **0.2954** (student discount), **0.3037** (international roaming).
  - **Why meaning-based search beats keywords & closest unanswerable**: Dense embeddings match paraphrases across vocabulary gaps (such as *"top-up money"* -> *"recharge amount"* or *"cheaper pack"* -> *"downgrade"*), where exact keyword overlap fails on 3 of 12 questions. Among unanswerable questions, *"Is international roaming available on the mobile app?"* (`0.3037`, nearest to `plan_change_policy.txt`) comes closest to being mistaken for answerable—followed closely by *"Does the company offer a student discount?"* (`0.2954`)—because both use plausible telecom/billing terminology that semantically resembles real policy text.
- **Calibration & grounded vs ungrounded answers**:
  - Calibrated rejection threshold (midpoint between `0.3340` and `0.3037`): **0.3188** (margin = **0.0303**—a narrow window where minor embedding build differences could shift borderline queries).
  - Grounded prompt: **12 / 12** answerable responses contain the expected fact; **4 / 4** unanswerable questions return the exact fallback `"I don't have enough information to answer that."` without calling the model.
  - Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold): all **16** questions received the identical confident hallucination (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).
- **Chunk-size experiment (`size=200, overlap=30`)**:
  - Total chunks: **25** (`cancellation`: 4, `plan_change`: 5, `recharge_and_refund`: 6, `retention_offers`: 5, `technical_support`: 5).
  - Expected fact present in top-3 retrieved chunks: **11 / 12** (vs **12 / 12** at 400/60).
  - Grounded answers containing the expected fact: **8 / 12** (vs **12 / 12** at 400/60).
  - Why smaller chunks lost information: Cutting policies into 200-character slices splits multi-clause sentences and separates conditions from their remedies across boundaries, so top-3 retrieval either misses the qualifying clause or surfaces truncated sentence fragments.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

- Executed `build_brief(subscriber_id)` across all 15 subscribers in `outputs/retention_priority.csv`:
  - Re-scored each subscriber from SQLite (`data/tataplay.db`) via shared `features.py` (with `None -> NaN` normalisation) and verified agreement with `outputs/test_scores.csv` within `1e-4`.
  - Valid & consistent Pydantic `RetentionBrief` outputs: **15 / 15** (all carrying `retention_offers_policy.txt` as `policy_source`; **1** rate-limited call recovered).
- **Risk band & action counts**:
  - Risk bands: **High: 14**, **Medium: 1**, **Low: 0** *(note: `TP01015` has churn probability `0.4021`, just above the `0.40` High cut-off on this library build)*.
  - Distinct recommended actions:
    - `"Offer an auto-renew setup call and a 7 day grace extension."`: **4**
    - `"Offer a loyalty discount of 15 percent on the next three recharges."`: **4**
    - `"Offer a free add-on pack for 2 months."`: **6**
    - `"No retention offer applies; keep monitoring the account."`: **1**
- **Policy rule verification table**:

| Policy Rule Condition (`retention_offers_policy.txt`) | Subscribers Matching | Count | Verified Brief Action & Source |
| --- | --- | ---: | --- |
| `High` risk AND `failed_recharges_6m >= 3` | `TP00798`, `TP02346`, `TP00188`, `TP02113` | 4 | Auto-renew setup call + 7-day grace extension (`retention_offers_policy.txt`) |
| `High` risk AND `failed_recharges_6m < 3` AND `tenure_months >= 12` | `TP02228`, `TP00923`, `TP02317`, `TP01015` | 4 | 15% loyalty discount on next 3 recharges (`retention_offers_policy.txt`) |
| `High` risk AND `failed_recharges_6m < 3` AND `tenure_months < 12` | `TP00986`, `TP00453`, `TP00061`, `TP01620`, `TP00834`, `TP00447` | 6 | Free add-on pack for 2 months (`retention_offers_policy.txt`) |
| `Medium` or `Low` risk | `TP01548` | 1 | No retention offer applies; keep monitoring (`retention_offers_policy.txt`) |

## Limitations and Next Steps

1. **Synthetic data and simplified generative rules**: All subscriber, recharge, ticket, and policy records were generated synthetically; real Tata Play production data will contain noisier seasonality, regional pricing promotions, and unexpected payment failure modes requiring re-calibration.
2. **Single observation window**: Features span a single 6-month snapshot ending `2026-03-31` predicting April 2026 churn, which cannot capture multi-year seasonality or concept drift; rolling backtesting across multiple monthly snapshots should be implemented before deployment.
3. **Deterministic offline mock LLM**: Part D relies on `mock_llm.py` rather than a hosted LLM, so prompt robustness against adversarial wording, subtle sarcasm, or unstructured multi-paragraph tickets has not been tested against a live model (`LLM_MODE=live` should be benchmarked on a labelled holdout set).
4. **Test-set-based priority list**: `outputs/retention_priority.csv` ranks held-out test subscribers whose actual April 2026 churn outcome is already known, making it an illustration of expected-revenue prioritisation rather than a live prospective campaign evaluation.
5. **Thin RAG rejection-threshold margin**: Only a `0.0303` cosine-similarity gap separates the lowest answerable query (`0.3340`) from the highest unanswerable query (`0.3037`); expanding the policy corpus, adding a cross-encoder reranker, or prompting explicit abstention verification would improve out-of-scope safety.
#   T a t a P l a y - C o p i l o t  
 