# Decisions Log

Every number below comes from the repo's own notebooks and `reports/` files.

## Data cleaning and features

| # | Issue | Evidence | Decision | Why |
|---|---|---|---|---|
| 1 | `TotalCharges` stored as text, blank for some customers | 11 blank rows, all with tenure 0 | Converted to numeric and set the blanks to 0 | Brand-new customers who were not billed yet; keeps all 7,043 customers |
| 2 | "No internet service" and "No phone service" labels | 6 add-on columns plus `MultipleLines` | Collapsed to "No" | `InternetService` and `PhoneService` already carry that information |
| 3 | `SeniorCitizen` coded 0/1 | all rows | Converted to No/Yes | Consistent with the other yes/no columns |
| 4 | Duplicate customer IDs | 0 (asserted unique) | None needed | Checked |
| 5 | Class imbalance | churn rate 26.5% | Handled through metrics and the contact threshold, not resampling | Accuracy alone would mislead (see #10) |
| 6 | 13 engineered features added | 31 features in the final model | Kept all 13 engineered features and dropped the original `TotalCharges` | Cross-validated ROC-AUC was the same for all four feature sets: 0.846, 0.8454, 0.8453, 0.8454 (std about 0.012) |
| 7 | Redundant features | `MonthlyCharges` vs `avg_monthly_spend` r = 0.996; `addon_count` vs `num_services` r = 0.98; `tenure` vs `TotalCharges` r = 0.83 | Dropped `TotalCharges` only; kept the others | No loss of accuracy, but related features share credit in explanations (limitation) |
| 8 | Train/test split | 5,634 / 1,409, stratified, `random_state=42`; churn 26.5% in both; 0 customers in both | Test set untouched until the final evaluation | Avoids leakage and optimistic estimates |

## Modeling

| # | Issue | Evidence | Decision | Why |
|---|---|---|---|---|
| 9 | Baseline | Logistic regression: ROC-AUC 0.845, PR-AUC 0.661, train ROC-AUC 0.852 | Reference score to beat | Simple and interpretable; small train/validation gap |
| 10 | Accuracy is misleading | "Always stays" scores 73.5% accuracy with 0 recall | Judge by PR-AUC, recall, calibration, and profit | Only 26.5% of customers churn |
| 11 | Class weights | Balanced logistic regression: recall 0.791 vs 0.533, precision 0.517 vs 0.661, same ROC-AUC (0.845) | Used the unweighted model | Weights change the cut-off behavior but inflate probabilities, which the profit math needs honest |
| 12 | Default random forest overfits | Train PR-AUC 1.000 vs validation 0.616 (gap 0.384) | Tuned depth and leaf size | Tuned gap fell to 0.061 |
| 13 | Weighted tree models have worse probabilities | Brier 0.1599 (XGBoost with scale_pos_weight) vs 0.1351 (logistic regression) | Avoided weighted models | Probability quality matters for the ROI step |
| 14 | Hyperparameter search | 25 random candidates, 5-fold CV, scored on PR-AUC | Best settings saved in `best_model.json` | PR-AUC suits an imbalanced target |
| 15 | Model choice | Fresh-fold PR-AUC: logistic 0.662 (std 0.030), tuned random forest 0.661 (0.022), tuned XGBoost 0.664 (0.025) | Chose logistic regression | All within noise; picked the simplest and most explainable |

## Evaluation and business decision

| # | Issue | Evidence | Decision | Why |
|---|---|---|---|---|
| 16 | Final test evaluation (done once) | ROC-AUC 0.841 (0.820 to 0.862), PR-AUC 0.635 (0.578 to 0.687), Brier 0.138 | Reported as is, with 95% bootstrap ranges | Only 374 churners in the test set |
| 17 | Calibration | Predicted vs actual churn rate by decile: largest gap 5.2 points (decile 6), average 1.8 | Probabilities used in the profit calculation | Close agreement in every decile |
| 18 | Targeting power | Top 10% by risk reaches 28.1% of churners; top 20% reaches 49.5% (lift 2.47); top 30% reaches 65.5% | Reported in README | Business-readable result |
| 19 | Business assumptions | Contact cost $10, 20% discount for 12 months, 30% acceptance | Placeholders, not company data | Sensitivity analysis tests them |
| 20 | Contact policy | Policy A (contact if expected profit > 0): 42.2% contacted, $30.76 per customer (25.63 to 35.83). Policy B (probability >= 0.22): 45.6% contacted, $30.96. Contact everyone: $13.39 (7.36 to 19.73). Contact nobody: $0 | Recommend Policy A | The ranges for A and B overlap, so they perform alike; A also uses each customer's bill |
| 21 | Break-even acceptance rate | 3.5% for the fixed Policy A contact list | Campaign is robust to a low acceptance rate | Profit turns negative only in the high-cost, low-acceptance corner (10% acceptance with a $40 contact cost) |
| 22 | Explanations | Linear SHAP contributions plus baseline reproduce the model's log-odds exactly (True) | Used direct computation in the app | The `shap.LinearExplainer` cross-check printed False because shap subsampled the background to 100 rows. Re-run with a full-size masker (see notebook 07) |
| 23 | App | Committed model loads and scores; example customers score 82% and 2% | Streamlit app shares `add_features` and the saved pipeline with the notebooks | One source of truth; no training/serving mismatch |