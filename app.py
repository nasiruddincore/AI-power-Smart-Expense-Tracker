from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Smart Expense Tracker", page_icon="💸", layout="wide")

try:
    from data.generate_sample_data import seed_sample_data
    from src.tracker_engine import (
        USD_RATES,
        add_recurring_rule,
        add_transaction,
        compute_budget_status,
        delete_transaction,
        fetch_budgets,
        fetch_recurring_rules,
        fetch_transactions_df,
        import_csv_bytes,
        init_db,
        parse_receipt_ocr_stub,
        run_due_recurring_rules,
        save_report_files,
        suggest_category,
        upsert_budget,
    )
except Exception as import_err:
    st.error("Failed to load project modules. Check `src/tracker_engine.py` and `data/generate_sample_data.py`:")
    st.exception(import_err)
    st.stop()

try:
    from src.ml_categorizer import train_category_model

    ML_AVAILABLE = True
except Exception:
    train_category_model = None
    ML_AVAILABLE = False

init_db()

CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Transport",
    "Housing & Bills",
    "Shopping",
    "Entertainment",
    "Income",
    "Uncategorized",
]
CURRENCIES = list(USD_RATES.keys())

MULTI_COLOR_PALETTE = [
    "#FF4B4B",
    "#FF9F1C",
    "#2EC4B6",
    "#3A86FF",
    "#8338EC",
    "#FF006E",
    "#06D6A0",
    "#FFB703",
]

# --- Sidebar Controls ---
st.sidebar.title("🎨 Studio & Controls")
insta_mode = st.sidebar.toggle("📸 Instagram Post Mode (1080×1080)", value=False)
base_currency = st.sidebar.selectbox("Base Currency", CURRENCIES, index=CURRENCIES.index("INR"))

if st.sidebar.button("🌱 Load Sample Data", use_container_width=True):
    seed_sample_data(base_currency=base_currency)
    st.sidebar.success("Sample transactions, budgets & rules loaded.")
    st.rerun()

if st.sidebar.button("🔁 Run Due Recurring Rules", use_container_width=True):
    processed = run_due_recurring_rules(base_currency=base_currency)
    st.sidebar.success(f"Processed {processed} due recurring rule(s).")
    st.rerun()

if ML_AVAILABLE and train_category_model is not None:
    if st.sidebar.button("🧠 Retrain ML Categorizer", use_container_width=True):
        info = train_category_model()
        st.sidebar.success(f"Model trained ({info['mode']}, {info['classes']} classes).")

# Auto-seed once if DB is completely empty so dashboard is ready out of the box
df_all = fetch_transactions_df(base_currency=base_currency)
if df_all.empty and not st.session_state.get("auto_seeded", False):
    seed_sample_data(base_currency=base_currency)
    st.session_state["auto_seeded"] = True
    df_all = fetch_transactions_df(base_currency=base_currency)

available_months = (
    sorted(df_all["month"].unique().tolist(), reverse=True)
    if not df_all.empty
    else [datetime.now().strftime("%Y-%m")]
)
selected_month = st.sidebar.selectbox("Reporting Month", available_months)

# --- Multi-Color Modern CSS + Optional 1080x1080 Instagram Square Frame ---
insta_css = """
.block-container {
    width: 1080px !important;
    min-height: 1080px !important;
    max-width: 1080px !important;
    margin: 24px auto !important;
    padding: 36px !important;
    border-radius: 28px !important;
    background: linear-gradient(145deg, #fff8fb 0%, #f3f7ff 48%, #f1fcf9 100%) !important;
    border: 4px solid transparent !important;
    box-shadow: 0 20px 50px rgba(58, 134, 255, 0.16) !important;
}
""" if insta_mode else """
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
}
"""

st.markdown(
    f"""
    <style>
    {insta_css}
    .hero-banner {{
        background: linear-gradient(120deg, #ff006e 0%, #8338ec 45%, #3a86ff 80%, #06d6a0 100%);
        color: #ffffff;
        padding: 22px 26px;
        border-radius: 20px;
        margin-bottom: 18px;
        box-shadow: 0 10px 24px rgba(131, 56, 236, 0.22);
    }}
    .hero-banner h1 {{
        color: #ffffff !important;
        margin: 0 0 6px 0 !important;
        font-size: 2rem !important;
    }}
    .hero-banner p {{
        color: #f8f9fa !important;
        margin: 0 !important;
        font-size: 0.98rem !important;
        opacity: 0.95;
    }}
    div[data-testid="stMetric"] {{
        border-radius: 16px;
        padding: 14px 16px;
        border-left: 6px solid #3a86ff;
        background: linear-gradient(135deg, rgba(58, 134, 255, 0.08), rgba(6, 214, 160, 0.08));
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 10px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 12px;
        padding: 8px 16px;
        font-weight: 600;
        background: rgba(131, 56, 236, 0.08);
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(90deg, #3a86ff, #8338ec) !important;
        color: #ffffff !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Main Header ---
mode_badge = " • 📸 IG 1080×1080 Square" if insta_mode else ""
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>💸 Smart Expense Tracker{mode_badge}</h1>
        <p>Multi-currency ledger • Rule + ML auto-categorization • Budget burn alerts • Recurring rules • CSV & OCR ingestion</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Budget Alert Banners ---
budget_df = compute_budget_status(df_all, base_currency=base_currency, target_month=selected_month)
if not budget_df.empty:
    for _, alert in budget_df[budget_df["Utilization %"] >= 80].iterrows():
        banner = (
            f"Budget Alert — **{alert['Category']}** is at **{alert['Utilization %']}%** "
            f"({base_currency} {alert['Spent']:,.2f} / {alert['Limit']:,.2f}) for {selected_month}."
        )
        if alert["Utilization %"] >= 100:
            st.error(banner)
        else:
            st.warning(banner)

# --- Top KPI Cards ---
month_df = df_all[df_all["month"] == selected_month] if not df_all.empty else pd.DataFrame()
total_income = float(month_df.loc[month_df["tx_type"] == "INCOME", "amount_base"].sum()) if not month_df.empty else 0.0
total_expense = (
    float(month_df.loc[month_df["tx_type"] == "EXPENSE", "amount_base"].abs().sum()) if not month_df.empty else 0.0
)
net_cashflow = total_income - total_expense
savings_rate = (net_cashflow / total_income * 100.0) if total_income > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("💚 Monthly Income", f"{base_currency} {total_income:,.2f}")
k2.metric("❤️ Monthly Expenses", f"{base_currency} {total_expense:,.2f}")
k3.metric("💙 Net Cashflow", f"{base_currency} {net_cashflow:,.2f}")
k4.metric("💜 Savings Rate", f"{savings_rate:.1f}%")

st.divider()

# --- Main Tabs ---
tab_dash, tab_ingest, tab_plan = st.tabs(
    ["📊 Dashboard & Ledger", "📥 Manual, CSV & OCR", "🎯 Budgets & Recurring"]
)

chart_height = 520 if insta_mode else 360

with tab_dash:
    if df_all.empty:
        st.info("No transactions found. Click **🌱 Load Sample Data** in the sidebar or add a transaction.")
    else:
        left_chart, right_chart = st.columns(2)

        with left_chart:
            st.subheader("🌈 Monthly Cashflow")
            monthly_agg = (
                df_all.groupby(["month", "tx_type"])["amount_base"]
                .apply(lambda s: s.abs().sum())
                .reset_index(name="Amount")
                .sort_values("month")
            )
            fig_bar = px.bar(
                monthly_agg,
                x="month",
                y="Amount",
                color="tx_type",
                barmode="group",
                color_discrete_map={"INCOME": "#06D6A0", "EXPENSE": "#FF006E"},
                labels={"month": "Month", "Amount": f"Amount ({base_currency})", "tx_type": "Type"},
                height=chart_height,
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.65)",
                margin=dict(l=16, r=16, t=28, b=16),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with right_chart:
            st.subheader(f"🍩 Category Spend ({selected_month})")
            exp_df = month_df[month_df["tx_type"] == "EXPENSE"] if not month_df.empty else pd.DataFrame()
            if exp_df.empty:
                st.write("No expense entries recorded for this month.")
            else:
                cat_agg = (
                    exp_df.groupby("category")["amount_base"]
                    .apply(lambda s: s.abs().sum())
                    .reset_index(name="Spend")
                    .sort_values("Spend", ascending=False)
                )
                fig_pie = px.pie(
                    cat_agg,
                    names="category",
                    values="Spend",
                    hole=0.42,
                    color_discrete_sequence=MULTI_COLOR_PALETTE,
                    height=chart_height,
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=16, r=16, t=28, b=16),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("🧾 Transaction Ledger")
        view_df = month_df.copy() if not month_df.empty else df_all.copy()
        cols = ["id", "date", "description", "category", "tx_type", "amount", "currency", "amount_base", "source"]
        formatted_df = view_df[cols].assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
        st.dataframe(formatted_df, use_container_width=True, hide_index=True)

        del_c1, del_c2 = st.columns([1, 3])
        with del_c1:
            del_id = st.selectbox("Delete Transaction ID", options=formatted_df["id"].tolist())
        with del_c2:
            st.write("")
            st.write("")
            if st.button("🗑️ Delete Selected"):
                delete_transaction(int(del_id))
                st.success(f"Removed transaction #{del_id}.")
                st.rerun()

        st.subheader("📤 Reports & Downloads")
        summary_txt = (
            f"Smart Expense Tracker Report ({selected_month})\n"
            f"Base Currency : {base_currency}\n"
            f"Total Income  : {total_income:,.2f}\n"
            f"Total Expense : {total_expense:,.2f}\n"
            f"Net Cashflow  : {net_cashflow:,.2f}\n"
            f"Savings Rate  : {savings_rate:.1f}%\n"
        )
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "⬇️ Ledger CSV",
            data=formatted_df.to_csv(index=False).encode("utf-8"),
            file_name=f"ledger_{selected_month}_{base_currency}.csv",
            mime="text/csv",
        )
        dl2.download_button(
            "⬇️ Summary TXT",
            data=summary_txt.encode("utf-8"),
            file_name=f"summary_{selected_month}_{base_currency}.txt",
            mime="text/plain",
        )
        if dl3.button("💾 Save Both to reports/"):
            csv_file, txt_file = save_report_files(selected_month, base_currency, formatted_df, summary_txt)
            st.success(f"Saved {csv_file.name} and {txt_file.name} in reports/.")

with tab_ingest:
    m_col, b_col = st.columns(2)

    with m_col:
        st.subheader("✍️ Add Transaction")
        with st.form("add_tx_form", clear_on_submit=True):
            tx_date = st.date_input("Date", value=datetime.now().date())
            tx_type = st.selectbox("Type", ["EXPENSE", "INCOME"])
            desc = st.text_input("Description", placeholder="e.g., Zomato lunch, Uber ride, Salary")
            amt = st.number_input("Amount", min_value=0.01, step=10.0, value=250.0)
            curr = st.selectbox("Currency", CURRENCIES, index=CURRENCIES.index(base_currency))
            cat = st.selectbox("Category", ["Auto-Detect"] + CATEGORIES)
            if st.form_submit_button("Save Transaction", use_container_width=True):
                add_transaction(
                    tx_date=datetime.combine(tx_date, datetime.min.time()),
                    description=desc,
                    amount=amt,
                    currency=curr,
                    base_currency=base_currency,
                    tx_type=tx_type,
                    category=cat,
                    source="manual",
                )
                st.session_state["last_desc"] = desc
                st.success("Transaction saved.")
                st.rerun()

        if st.session_state.get("last_desc"):
            st.caption(f"Last auto-category match: **{suggest_category(st.session_state['last_desc'])}**")

    with b_col:
        st.subheader("📄 CSV Statement Import")
        sample_csv = (
            "date,description,amount,currency,tx_type\n"
            "2026-12-02,Swiggy Lunch,-320,INR,EXPENSE\n"
            "2026-12-03,Freelance Payout,15000,INR,INCOME\n"
        )
        st.download_button("Download Sample CSV", data=sample_csv, file_name="sample_import.csv", mime="text/csv")

        csv_upload = st.file_uploader("Upload CSV", type=["csv"])
        if csv_upload is not None and st.button("Import CSV", use_container_width=True):
            try:
                count, errs = import_csv_bytes(csv_upload.getvalue(), base_currency=base_currency)
                st.success(f"Imported {count} row(s).")
                if errs:
                    st.warning("Skipped rows:\n" + "\n".join(errs))
                st.rerun()
            except Exception as exc:
                st.error(f"Import error: {exc}")

        st.divider()
        st.subheader("🧾 Receipt OCR Stub")
        receipt_upload = st.file_uploader("Upload Receipt Image", type=["png", "jpg", "jpeg", "webp"])
        if receipt_upload is not None and st.button("Parse Receipt (OCR Stub)", use_container_width=True):
            parsed = parse_receipt_ocr_stub(receipt_upload.name)
            for item in parsed:
                add_transaction(
                    tx_date=datetime.now(),
                    description=item["description"],
                    amount=item["amount"],
                    currency=item["currency"],
                    base_currency=base_currency,
                    tx_type=item["tx_type"],
                    source="ocr",
                )
            st.success(f"Added {len(parsed)} item(s) from receipt stub.")
            st.rerun()

with tab_plan:
    p1, p2 = st.columns(2)

    with p1:
        st.subheader("🎯 Monthly Budgets")
        with st.form("budget_form", clear_on_submit=True):
            b_cat = st.selectbox("Category", [c for c in CATEGORIES if c != "Income"])
            b_amt = st.number_input("Monthly Limit", min_value=1.0, step=500.0, value=5000.0)
            b_curr = st.selectbox("Currency", CURRENCIES, index=CURRENCIES.index(base_currency), key="b_curr")
            if st.form_submit_button("Save Budget", use_container_width=True):
                upsert_budget(b_cat, b_amt, b_curr)
                st.success(f"Saved budget for {b_cat}.")
                st.rerun()

        if not budget_df.empty:
            st.dataframe(budget_df, use_container_width=True, hide_index=True)
        elif fetch_budgets():
            st.caption("Budgets exist in DB; select a matching month to view burn.")

    with p2:
        st.subheader("🔄 Recurring Rules")
        with st.form("rec_form", clear_on_submit=True):
            r_desc = st.text_input("Description", placeholder="e.g., Monthly Rent")
            r_cat = st.selectbox("Category", CATEGORIES, key="r_cat")
            r_type = st.selectbox("Type", ["EXPENSE", "INCOME"], key="r_type")
            r_amt = st.number_input("Amount", min_value=0.01, step=100.0, value=1000.0, key="r_amt")
            r_curr = st.selectbox("Currency", CURRENCIES, index=CURRENCIES.index(base_currency), key="r_curr")
            r_freq = st.selectbox("Frequency", ["monthly", "weekly"])
            r_next = st.date_input("Next Run Date", value=datetime.now().date())
            if st.form_submit_button("Add Rule", use_container_width=True):
                add_recurring_rule(
                    description=r_desc,
                    category=r_cat,
                    tx_type=r_type,
                    amount=r_amt,
                    currency=r_curr,
                    frequency=r_freq,
                    next_run=datetime.combine(r_next, datetime.min.time()),
                )
                st.success("Recurring rule created.")
                st.rerun()

        rules = fetch_recurring_rules()
        if rules:
            st.dataframe(pd.DataFrame(rules), use_container_width=True, hide_index=True)