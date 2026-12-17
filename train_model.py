"""Retrain the final churn model locally and save churn_model.joblib.

Same steps as the notebook: stratified 80:20 split, validation split from the
training data, Logistic Regression (class_weight='balanced'), threshold chosen
on validation data. Needs fintech_after_eda.csv in the same folder.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("fintech_after_eda.csv")

X = df.drop(columns=["churn_90d", "customer_id"])
y = df["churn_90d"]
X["avg_spend_per_transaction"] = (
    X["monthly_spend_inr"] / X["monthly_transactions"].replace(0, np.nan)
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore"))]),
         categorical_features),
    ]
)

# Validation split from the training data (test data stays untouched)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
)

X_tr_p = preprocessor.fit_transform(X_tr)
X_val_p = preprocessor.transform(X_val)
X_test_p = preprocessor.transform(X_test)

model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
model.fit(X_tr_p, y_tr)

val_prob = model.predict_proba(X_val_p)[:, 1]
test_prob = model.predict_proba(X_test_p)[:, 1]
print("Validation ROC-AUC:", round(roc_auc_score(y_val, val_prob), 4))
print("Validation PR-AUC :", round(average_precision_score(y_val, val_prob), 4))
print("Test ROC-AUC      :", round(roc_auc_score(y_test, test_prob), 4))
print("Test PR-AUC       :", round(average_precision_score(y_test, test_prob), 4))

# Thresholds chosen on validation data
prec, rec, thr = precision_recall_curve(y_val, val_prob)
f1_vals = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
best_thr = float(thr[f1_vals.argmax()])
med_thr = float(thr[rec[:-1] >= 0.80].max())
med_thr = min(med_thr, best_thr * 0.9)
print(f"High cutoff: {best_thr:.3f} | Medium cutoff: {med_thr:.3f}")

income_edges = df["annual_income_inr"].quantile([0.25, 0.50, 0.75]).tolist()

joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": model,
        "feature_columns": X_train.columns.tolist(),
        "high_threshold": best_thr,
        "medium_threshold": med_thr,
        "income_edges": income_edges,
    },
    "churn_model.joblib",
)
print("Saved churn_model.joblib")

# Risk report on the test set
report = pd.DataFrame(
    {
        "customer_id": df.loc[X_test.index, "customer_id"].values,
        "churn_probability": test_prob.round(4),
        "predicted_churn": (test_prob >= best_thr).astype(int),
        "actual_churn": y_test.values,
    }
)
report["risk_category"] = np.select(
    [report["churn_probability"] >= best_thr, report["churn_probability"] >= med_thr],
    ["High", "Medium"],
    default="Low",
)
print(report.groupby("risk_category")["actual_churn"].agg(["count", "sum", "mean"]))
report.to_csv("customer_churn_risk_report.csv", index=False)
print("Saved customer_churn_risk_report.csv")
