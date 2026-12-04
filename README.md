# 💸 AI power(Smart-Expense-Tracker) 📊

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQLAlchemy-003B57?logo=sqlite&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Naive%20Bayes-F7931E?logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-06D6A0)

A full-stack **Smart Expense Tracker Web App** built with **Python**, **Streamlit**, **Pandas**, **Plotly**, **SQLAlchemy (SQLite)**, and **Scikit-learn** (`TfidfVectorizer` + `MultinomialNB` + `joblib`). Includes multi-currency conversion, budget burn alerts, CSV & OCR receipt ingestion stubs, recurring rules, ML auto-categorization fallback, report exports, and a `1080×1080` Instagram-ready visual mode.

---

## ✨ Key Features

* 💱 **Multi-Currency Conversion:** Convert and view transactions, budgets, and reports across supported currencies (`INR`, `USD`, `EUR`, `GBP`, `AED`).
* 🤖 **Rule + ML Auto-Categorization:** Fast regex keyword rules first, with a `TfidfVectorizer` + `MultinomialNB` (`joblib`) fallback that can be retrained anytime from the sidebar 🧠.
* 🎯 **Budgets & Alert Thresholds:** Set monthly category budgets with **80% warning** ⚠️ and **100%+ exceeded** 🚨 alerts.
* 📥 **Manual, CSV & OCR Ingestion:** Add transactions manually ✍️, import CSV statements 📄, or parse sample receipts with the OCR stub 🧾.
* 🔄 **Recurring Rules:** Schedule weekly or monthly income/expense rules and trigger due runs with one click 🔁.
* 📤 **Reports & Exports:** Download ledger CSV and summary TXT reports, or save them directly to `reports/`.
* 📸 **Multi-Color UI & Instagram 1080×1080 Mode:** Toggle square `1080×1080` framing with vibrant multi-color charts and cards for social sharing.

---

## 📁 Project Structure

```text
Smart-Expense-Tracker/
├── app.py                        # Streamlit frontend dashboard, KPIs, charts, tabs & IG mode
├── src/
│   ├── __init__.py
│   ├── tracker_engine.py         # SQLAlchemy models, FX conversion, rules, CSV/OCR, budgets & reports
│   └── ml_categorizer.py         # TF-IDF + MultinomialNB training, persistence & prediction
├── data/
│   ├── generate_sample_data.py   # Synthetic multi-month transactions, budgets & recurring rules seeder
│   └── expenses.db               # SQLite database (auto-created on init/seed)
├── models/
│   └── category_nb.joblib        # Saved scikit-learn classification pipeline
├── reports/                      # Saved CSV and summary TXT exports
├── requirements.txt
└── README.md
💻 PowerShell Setup & Run Commands

    Note for Windows / Restricted Environments: Use python -m pip and python -m streamlit instead of calling .exe wrappers directly if Windows Application Control blocks standalone executables.

1. Navigate to Project & Activate Virtual Environment
PowerShell

cd "F:\IIT DELHI-1\IIP Project- Fullstack development-2026\Smart-Expense-Tracker"

# Create virtual environment (if not already present)
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

2. Install Dependencies
PowerShell

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

3. Verify Syntax, Seed Sample Data & Launch Streamlit
PowerShell

# Check syntax across all project Python files
python -m py_compile app.py src\tracker_engine.py src\ml_categorizer.py data\generate_sample_data.py

# Seed sample transactions, budgets, and recurring rules
python data\generate_sample_data.py

# Start the Streamlit web app
python -m streamlit run app.py

4. Useful PowerShell Maintenance Commands
PowerShell

# Quick import and database check
python -c "from src.tracker_engine import init_db, fetch_transactions_df; init_db(); print(len(fetch_transactions_df()))"

# Train / refresh the ML categorizer model
python -c "from src.ml_categorizer import train_category_model; print(train_category_model())"

# Run Streamlit on an alternate port if 8501 is in use
python -m streamlit run app.py --server.port 8502
