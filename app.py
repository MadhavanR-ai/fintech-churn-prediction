import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FinTech Churn Predictor", page_icon="🏦", layout="wide")

MODEL_PATH = "churn_model.joblib"
REPORT_PATH = "customer_churn_risk_report.csv"
INCOME_LABELS = ["Low", "Mid", "High", "Very_High"]


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_report():
    if os.path.exists(REPORT_PATH):
        return pd.read_csv(REPORT_PATH)
    return None


if not os.path.exists(MODEL_PATH):
    st.error(f"'{MODEL_PATH}' not found. Run the save-model cell in the notebook and keep the file next to app.py.")
    st.stop()

art = load_artifact()
prep = art["preprocessor"]
model = art["model"]
feature_columns = art["feature_columns"]
high_thr = art["high_threshold"]
med_thr = art["medium_threshold"]
edges = art.get("income_edges", [36648.0, 52124.0, 73952.0])


def income_group(income):
    if income <= edges[0]:
        return INCOME_LABELS[0]
    if income <= edges[1]:
        return INCOME_LABELS[1]
    if income <= edges[2]:
        return INCOME_LABELS[2]
    return INCOME_LABELS[3]


def risk_category(p):
    if p >= high_thr:
        return "High"
    if p >= med_thr:
        return "Medium"
    return "Low"


st.title("🏦 FinTech Savings Account Churn Predictor")
st.caption("Predict the probability that a customer churns within the next 90 days.")

tab_predict, tab_insights, tab_report = st.tabs(
    ["🔮 Predict churn", "💡 Business insights", "📋 Risk report"]
)

# ---------------------------------------------------------------- Predict
with tab_predict:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Profile")
        age = st.number_input("Age", 18, 80, 36)
        region = st.selectbox("Region", ["Metro", "Tier 1", "Tier 2", "Rural"])
        employment = st.selectbox(
            "Employment type",
            ["Salaried", "Self-employed", "Gig/Contract", "Unemployed", "Student", "unknown"],
        )
        income = st.number_input("Annual income (INR)", 12000.0, 2500000.0, 52000.0, step=1000.0)
        risk_segment = st.selectbox("Risk segment", ["Low", "Medium", "High"])
    with c2:
        st.subheader("Account & activity")
        tenure = st.slider("Account tenure (months)", 1, 72, 24)
        app_plan = st.selectbox("App plan", ["Basic", "Plus", "Premium", "unknown"])
        txns = st.number_input("Monthly transactions", 0, 40, 7)
        spend = st.number_input("Monthly spend (INR)", 0.0, 50000.0, 700.0, step=50.0)
        balance = st.number_input("Average balance (INR)", 0.0, 1000000.0, 7300.0, step=100.0)
    with c3:
        st.subheader("Engagement & friction")
        failed = st.slider("Failed payments (6m)", 0, 10, 0)
        tickets = st.slider("Support tickets (6m)", 0, 10, 0)
        last_login = st.slider("Days since last login", 0, 365, 9)
        goal = st.checkbox("Has savings goal")
        auto_save = st.checkbox("Auto-save enabled")

    if st.button("Predict churn risk", type="primary"):
        row = {
            "age": float(age),
            "region": region,
            "employment_type": employment,
            "annual_income_inr": float(income),
            "account_tenure_months": int(tenure),
            "app_plan": app_plan,
            "risk_segment": risk_segment,
            "monthly_transactions": int(txns),
            "monthly_spend_inr": float(spend),
            "average_balance_inr": float(balance),
            "failed_payments_6m": float(failed),
            "support_tickets_6m": int(tickets),
            "days_since_last_login": float(last_login),
            "has_savings_goal": int(goal),
            "auto_save_enabled": int(auto_save),
            "income_group": income_group(income),
            "avg_spend_per_transaction": (spend / txns) if txns > 0 else np.nan,
        }
        X_new = pd.DataFrame([row])[feature_columns]
        prob = float(model.predict_proba(prep.transform(X_new))[:, 1][0])
        cat = risk_category(prob)

        m1, m2 = st.columns(2)
        m1.metric("Churn probability", f"{prob:.1%}")
        m2.metric("Risk category", cat)
        st.progress(min(prob, 1.0))

        if cat == "High":
            st.error("High risk: contact this customer immediately with a personalised retention offer.")
        elif cat == "Medium":
            st.warning("Medium risk: include in engagement campaigns and monitor activity.")
        else:
            st.success("Low risk: no retention spend needed right now.")

        st.caption(f"Cutoffs: Medium ≥ {med_thr:.3f}, High ≥ {high_thr:.3f}")

        reasons = []
        if failed >= 2:
            reasons.append("2 or more failed payments")
        if tickets >= 2:
            reasons.append("2 or more support tickets")
        if tenure <= 12:
            reasons.append("new account (12 months or less)")
        if not auto_save:
            reasons.append("auto-save is off")
        if risk_segment == "High":
            reasons.append("High risk segment")
        if last_login > 16:
            reasons.append("inactive for a long time")
        if reasons:
            st.write("**Risk factors present:** " + ", ".join(reasons))

# --------------------------------------------------------------- Insights
with tab_insights:
    st.subheader("What drives churn (model coefficients)")
    try:
        names = prep.get_feature_names_out()
        coefs = pd.Series(model.coef_[0], index=names).sort_values()
        top = pd.concat([coefs.head(8), coefs.tail(8)])
        top.index = [n.replace("num__", "").replace("cat__", "") for n in top.index]
        st.bar_chart(top)
        st.caption("Positive = increases churn risk, negative = reduces it (features are standardised).")
    except Exception as exc:
        st.info(f"Coefficient chart unavailable: {exc}")

    st.subheader("Key findings from EDA")
    st.markdown(
        """
- **Failed payments:** customers with 2+ failures churn at about 15.8% vs 4.2% for the rest.
- **Support tickets:** 2+ tickets means about 10.7% churn vs 4.2%.
- **Tenure:** churn falls steadily from 8.4% (first 15 months) to 2.3% (58+ months).
- **Risk segment:** High segment churns at 12.3% vs 3.5% for Low.
- **Auto-save:** enabled customers churn at 3.8% vs 5.7%; savings goal helps too (4.5% vs 5.4%).
- **Inactivity:** longest-inactive quintile churns at 7.1% vs 3.8% for the most active.
"""
    )
    st.subheader("Recommended retention actions")
    st.markdown(
        """
- **High risk:** personal outreach, fee waiver or cashback, priority support.
- **Medium risk:** nudges to enable auto-save and set a savings goal, in-app engagement campaigns.
- **Low risk:** standard communication, no retention spend.
- **Friction fixes:** proactive help after failed payments and repeat support tickets.
- **Onboarding:** dedicated programme for accounts in their first 12 months.
"""
    )

# ----------------------------------------------------------------- Report
with tab_report:
    report = load_report()
    if report is None:
        st.info(f"Place '{REPORT_PATH}' next to app.py to see the customer risk report.")
    else:
        summary = report.groupby("risk_category")["actual_churn"].agg(
            customers="count", churned="sum", churn_rate="mean"
        )
        summary["churn_rate"] = (summary["churn_rate"] * 100).round(2)
        st.subheader("Churn rate by risk category (test set)")
        st.dataframe(summary)
        st.bar_chart(summary["churn_rate"])
        level = st.selectbox("Filter by risk", ["All", "High", "Medium", "Low"])
        view = report if level == "All" else report[report["risk_category"] == level]
        st.dataframe(view.sort_values("churn_probability", ascending=False), use_container_width=True)
        st.download_button(
            "Download report CSV", view.to_csv(index=False), "churn_risk_report.csv", "text/csv"
        )
