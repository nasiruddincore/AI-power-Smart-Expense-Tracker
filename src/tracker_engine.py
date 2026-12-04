from __future__ import annotations

import io
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from dateutil.relativedelta import relativedelta
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    select,
)
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "expenses.db"
engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()

USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.5,
    "EUR": 0.92,
    "GBP": 0.79,
    "AED": 3.67,
}

CATEGORY_RULES: dict[str, list[str]] = {
    "Food & Dining": [r"\bzomato\b", r"\bswiggy\b", r"\bcafe\b", r"\bcoffee\b", r"\brestaurant\b", r"\blunch\b", r"\bdinner\b", r"\bsnacks\b"],
    "Groceries": [r"\bgrocery\b", r"\bsupermart\b", r"\bbigbasket\b", r"\bblinkit\b", r"\bmilk\b", r"\bproduce\b", r"\bpantry\b"],
    "Transport": [r"\buber\b", r"\bola\b", r"\bmetro\b", r"\bfuel\b", r"\bpetrol\b", r"\bcommute\b", r"\bflight\b", r"\btrain\b"],
    "Housing & Bills": [r"\brent\b", r"\belectric\b", r"\bwater\b", r"\bwifi\b", r"\bbroadband\b", r"\bairtel\b", r"\bbill\b"],
    "Shopping": [r"\bamazon\b", r"\bflipkart\b", r"\bmyntra\b", r"\bshopping\b", r"\bstand\b", r"\bstore\b"],
    "Entertainment": [r"\bnetflix\b", r"\bspotify\b", r"\bprime\b", r"\bcinema\b", r"\bmovie\b", r"\bsubscription\b"],
    "Income": [r"\bsalary\b", r"\bpayout\b", r"\brefund\b", r"\bfreelance\b", r"\bdividend\b", r"\bincome\b", r"\bcredit\b"],
}


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, nullable=False)
    description = Column(String(255), nullable=False, default="")
    category = Column(String(80), nullable=False, default="Uncategorized")
    tx_type = Column(String(20), nullable=False, default="EXPENSE")
    amount = Column(Float, nullable=False)
    currency = Column(String(10), nullable=False, default="INR")
    base_currency = Column(String(10), nullable=False, default="INR")
    amount_base = Column(Float, nullable=False)
    source = Column(String(20), nullable=False, default="manual")
    created_at = Column(DateTime, default=datetime.utcnow)


class Budget(Base):
    __tablename__ = "budgets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    category = Column(String(80), nullable=False, unique=True)
    monthly_limit = Column(Float, nullable=False)
    currency = Column(String(10), nullable=False, default="INR")


class RecurringRule(Base):
    __tablename__ = "recurring_rules"

    id = Column(Integer, primary_key=True, autoincrement=True)
    description = Column(String(255), nullable=False)
    category = Column(String(80), nullable=False)
    tx_type = Column(String(20), nullable=False, default="EXPENSE")
    amount = Column(Float, nullable=False)
    currency = Column(String(10), nullable=False, default="INR")
    frequency = Column(String(20), nullable=False, default="monthly")
    next_run = Column(DateTime, nullable=False)
    active = Column(Boolean, default=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def convert_amount(amount: float, from_curr: str, to_curr: str) -> float:
    from_curr = from_curr.upper()
    to_curr = to_curr.upper()
    if from_curr == to_curr:
        return round(float(amount), 2)
    r_from = USD_RATES.get(from_curr, 1.0)
    r_to = USD_RATES.get(to_curr, 1.0)
    return round((float(amount) / r_from) * r_to, 2)


def suggest_category(description: str, tx_type: str = "EXPENSE", use_ml_fallback: bool = True) -> str:
    text = (description or "").strip().lower()
    if tx_type.upper() == "INCOME":
        return "Income"
    for category, patterns in CATEGORY_RULES.items():
        if category == "Income":
            continue
        if any(re.search(pat, text) for pat in patterns):
            return category

    if use_ml_fallback:
        try:
            from src.ml_categorizer import predict_category_ml

            ml_cat = predict_category_ml(description)
            if ml_cat:
                return ml_cat
        except Exception:
            pass

    return "Uncategorized"


def add_transaction(
    tx_date: datetime,
    description: str,
    amount: float,
    currency: str,
    base_currency: str,
    tx_type: str = "EXPENSE",
    category: str | None = None,
    source: str = "manual",
) -> Transaction:
    clean_amount = abs(float(amount))
    chosen_cat = category if (category and category != "Auto-Detect") else suggest_category(description, tx_type)
    converted = convert_amount(clean_amount, currency, base_currency)
    signed_base = converted if tx_type.upper() == "INCOME" else -converted

    with SessionLocal() as db:
        row = Transaction(
            date=tx_date,
            description=description.strip() or "Untitled Transaction",
            category=chosen_cat,
            tx_type=tx_type.upper(),
            amount=clean_amount,
            currency=currency.upper(),
            base_currency=base_currency.upper(),
            amount_base=signed_base,
            source=source,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row


def delete_transaction(tx_id: int) -> None:
    with SessionLocal() as db:
        row = db.get(Transaction, tx_id)
        if row:
            db.delete(row)
            db.commit()


def fetch_transactions_df(base_currency: str = "INR") -> pd.DataFrame:
    with SessionLocal() as db:
        rows = db.execute(select(Transaction).order_by(Transaction.date.desc(), Transaction.id.desc())).scalars().all()

    if not rows:
        return pd.DataFrame(
            columns=[
                "id", "date", "month", "description", "category",
                "tx_type", "amount", "currency", "amount_base", "source"
            ]
        )

    records: list[dict[str, Any]] = []
    for r in rows:
        amt_in_base = convert_amount(r.amount, r.currency, base_currency)
        signed_amt = amt_in_base if r.tx_type == "INCOME" else -amt_in_base
        records.append({
            "id": r.id,
            "date": pd.to_datetime(r.date),
            "month": pd.to_datetime(r.date).strftime("%Y-%m"),
            "description": r.description,
            "category": r.category,
            "tx_type": r.tx_type,
            "amount": r.amount,
            "currency": r.currency,
            "amount_base": signed_amt,
            "source": r.source,
        })

    return pd.DataFrame(records)


def import_csv_bytes(file_bytes: bytes, base_currency: str, default_currency: str = "INR") -> tuple[int, list[str]]:
    errors: list[str] = []
    df = pd.read_csv(io.BytesIO(file_bytes))
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = next((c for c in ["date", "tx_date", "transaction_date"] if c in df.columns), None)
    desc_col = next((c for c in ["description", "memo", "merchant", "narration"] if c in df.columns), None)
    amt_col = next((c for c in ["amount", "value", "debit", "credit"] if c in df.columns), None)

    if not date_col or not amt_col:
        raise ValueError("CSV must include a 'date' column and an 'amount' column.")

    imported_count = 0
    for idx, row in df.iterrows():
        try:
            raw_amt = float(str(row[amt_col]).replace(",", "").strip())
            if raw_amt == 0:
                continue
            tx_type = "INCOME" if raw_amt > 0 else "EXPENSE"
            if "type" in df.columns and pd.notna(row["type"]) and str(row["type"]).strip().upper() in {"EXPENSE", "INCOME"}:
                tx_type = str(row["type"]).strip().upper()

            curr = str(row["currency"]).strip().upper() if "currency" in df.columns and pd.notna(row["currency"]) else default_currency
            desc = str(row[desc_col]).strip() if desc_col and pd.notna(row[desc_col]) else f"CSV Entry #{idx + 1}"
            parsed_date = pd.to_datetime(row[date_col]).to_pydatetime()
            cat = str(row["category"]).strip() if "category" in df.columns and pd.notna(row["category"]) and str(row["category"]).strip() else None

            add_transaction(
                tx_date=parsed_date,
                description=desc,
                amount=abs(raw_amt),
                currency=curr,
                base_currency=base_currency,
                tx_type=tx_type,
                category=cat,
                source="csv",
            )
            imported_count += 1
        except Exception as exc:
            errors.append(f"Row {idx + 2}: {exc}")

    return imported_count, errors


def parse_receipt_ocr_stub(filename: str) -> list[dict[str, Any]]:
    lower = filename.lower()
    if any(k in lower for k in ["cafe", "coffee", "latte"]):
        return [
            {"description": "Cafe Latte & Sandwich", "amount": 360.0, "currency": "INR", "tx_type": "EXPENSE"},
            {"description": "Cafe Taxes & Charges", "amount": 36.0, "currency": "INR", "tx_type": "EXPENSE"},
        ]
    return [
        {"description": "Supermart Fresh Groceries", "amount": 540.0, "currency": "INR", "tx_type": "EXPENSE"},
        {"description": "Supermart Household Supplies", "amount": 410.0, "currency": "INR", "tx_type": "EXPENSE"},
    ]


def upsert_budget(category: str, monthly_limit: float, currency: str) -> None:
    with SessionLocal() as db:
        existing = db.execute(select(Budget).where(Budget.category == category)).scalar_one_or_none()
        if existing:
            existing.monthly_limit = float(monthly_limit)
            existing.currency = currency.upper()
        else:
            db.add(Budget(category=category, monthly_limit=float(monthly_limit), currency=currency.upper()))
        db.commit()


def fetch_budgets() -> list[dict[str, Any]]:
    with SessionLocal() as db:
        rows = db.execute(select(Budget).order_by(Budget.category)).scalars().all()
        return [
            {"id": b.id, "category": b.category, "monthly_limit": b.monthly_limit, "currency": b.currency}
            for b in rows
        ]


def add_recurring_rule(
    description: str,
    category: str,
    tx_type: str,
    amount: float,
    currency: str,
    frequency: str,
    next_run: datetime,
) -> RecurringRule:
    with SessionLocal() as db:
        rule = RecurringRule(
            description=description.strip() or "Recurring Rule",
            category=category,
            tx_type=tx_type.upper(),
            amount=abs(float(amount)),
            currency=currency.upper(),
            frequency=frequency.lower(),
            next_run=next_run,
            active=True,
        )
        db.add(rule)
        db.commit()
        db.refresh(rule)
        return rule


def fetch_recurring_rules() -> list[dict[str, Any]]:
    with SessionLocal() as db:
        rows = db.execute(select(RecurringRule).order_by(RecurringRule.next_run)).scalars().all()
        return [
            {
                "id": r.id,
                "description": r.description,
                "category": r.category,
                "tx_type": r.tx_type,
                "amount": r.amount,
                "currency": r.currency,
                "frequency": r.frequency,
                "next_run": r.next_run.strftime("%Y-%m-%d"),
                "active": r.active,
            }
            for r in rows
        ]


def run_due_recurring_rules(base_currency: str, now: datetime | None = None) -> int:
    reference = now or datetime.now()
    created = 0
    with SessionLocal() as db:
        due_rules = db.execute(
            select(RecurringRule).where(RecurringRule.active.is_(True), RecurringRule.next_run <= reference)
        ).scalars().all()

        for rule in due_rules:
            add_transaction(
                tx_date=rule.next_run,
                description=f"[Recurring] {rule.description}",
                amount=rule.amount,
                currency=rule.currency,
                base_currency=base_currency,
                tx_type=rule.tx_type,
                category=rule.category,
                source="recurring",
            )
            if rule.frequency == "weekly":
                rule.next_run = rule.next_run + timedelta(days=7)
            else:
                rule.next_run = rule.next_run + relativedelta(months=1)
            created += 1

        db.commit()
    return created


def compute_budget_status(df: pd.DataFrame, base_currency: str, target_month: str) -> pd.DataFrame:
    budgets = fetch_budgets()
    if not budgets:
        return pd.DataFrame(columns=["Category", "Spent", "Limit", "Utilization %", "Status"])

    month_expenses = df[(df["month"] == target_month) & (df["tx_type"] == "EXPENSE")] if not df.empty else pd.DataFrame()
    spent_by_cat: dict[str, float] = {}
    if not month_expenses.empty:
        grp = month_expenses.groupby("category")["amount_base"].apply(lambda s: s.abs().sum())
        spent_by_cat = grp.to_dict()

    rows: list[dict[str, Any]] = []
    for b in budgets:
        limit_in_base = convert_amount(b["monthly_limit"], b["currency"], base_currency)
        spent = round(spent_by_cat.get(b["category"], 0.0), 2)
        pct = round((spent / limit_in_base * 100.0), 1) if limit_in_base > 0 else 0.0

        if pct >= 100:
            status = "Exceeded (100%+)"
        elif pct >= 80:
            status = "Warning (80%+)"
        else:
            status = "Healthy"

        rows.append({
            "Category": b["category"],
            "Spent": spent,
            "Limit": limit_in_base,
            "Utilization %": pct,
            "Status": status,
        })

    return pd.DataFrame(rows)


def save_report_files(month: str, base_currency: str, ledger_df: pd.DataFrame, summary_text: str) -> tuple[Path, Path]:
    csv_path = REPORTS_DIR / f"ledger_{month}_{base_currency}.csv"
    txt_path = REPORTS_DIR / f"summary_{month}_{base_currency}.txt"
    ledger_df.to_csv(csv_path, index=False)
    txt_path.write_text(summary_text, encoding="utf-8")
    return csv_path, txt_path
