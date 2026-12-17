# fintech-churn-prediction
Machine learning project to predict 90-day customer churn for a FinTech savings app, with a Streamlit app and MySQL storage.
# FinTech Savings Account Churn Prediction

Machine learning project that predicts whether a savings account customer will churn within the next 90 days, so the business can target retention campaigns.

## Problem
FinTech platforms lose customers who slowly become inactive. This project identifies at-risk customers early using demographics, account details, transaction behaviour and engagement data.

## Dataset
- 100,000 customer records, 17 columns
- Target: `churn_90d` (1 = churned, 0 = not churned)
- Highly imbalanced: only 5% churn

## Workflow
1. **Data cleaning:** missing values (median, group median, "unknown"), invalid ages (0, 110, 125) fixed, duplicates checked, outliers analysed with IQR
2. **EDA:** churn vs. demographics, balance, transactions, failed payments, support tickets, login activity
3. **Feature engineering:** `avg_spend_per_transaction`, One-Hot Encoding, StandardScaler, stratified 80:20 split
4. **Modelling:** 5 algorithms (Logistic Regression, Decision Tree, Random Forest, Extra Trees, XGBoost) x 3 imbalance strategies (baseline, class weight, SMOTENC) = 15 models
5. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix
6. **Threshold optimisation** on a validation set, final evaluation once on the test set
7. **Risk categories** (High / Medium / Low), Streamlit app, MySQL storage

## Final model
**Logistic Regression with class weighting** (ROC-AUC 0.739, PR-AUC 0.179). It performed as well as or better than tree-based models and is simple to explain.

| Metric (test set, threshold 0.701) | Value |
|---|---|
| Precision | 0.196 |
| Recall | 0.320 |
| F1 | 0.243 |

## Risk groups (test set)
| Risk | Customers | Churn rate |
|---|---|---|
| High | 1,636 | 19.6% |
| Medium | 9,315 | 5.4% |
| Low | 9,049 | 1.9% |

High-risk customers churn about 10x more than low-risk customers.

## Key findings
- 2 or more failed payments: about 15.8% churn vs 4.2%
- 2 or more support tickets: about 10.7% churn vs 4.2%
- New accounts (under 15 months) churn the most (8.4%), long-tenure accounts the least (2.3%)
- Auto-save enabled customers churn less (3.8% vs 5.7%)

## Retention suggestions
- High risk: personal outreach, offers, priority support
- Medium risk: nudges to enable auto-save and set savings goals
- Low risk: standard communication
- Fix friction early: help after failed payments and repeat support tickets
- Onboarding programme for the first 12 months

## Files
| File | Purpose |
|---|---|
| `notebook.ipynb` | Cleaning, EDA, modelling, evaluation |
| `app.py` | Streamlit app (prediction, insights, risk report) |
| `train_model.py` | Retrains the final model and saves `churn_model.joblib` |
| `db_load.py` | Loads cleaned data and risk report into MySQL |
| `churn_model.joblib` | Trained model and thresholds |
| `customer_churn_risk_report.csv` | Customer-level risk report |
| `fintech_after_eda.csv` | Cleaned dataset |

## Run the app
```
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, imbalanced-learn, Matplotlib, Seaborn, Streamlit, MySQL (SQLAlchemy)
