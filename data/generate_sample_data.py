from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tracker_engine import (  # noqa: E402
    add_recurring_rule,
    add_transaction,
    init_db,
    upsert_budget,
)


def seed_sample_data(base_currency: str = "INR") -> None:
    init_db()
    rng = random.Random(42)
    today = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)

    sample_expenses = [
        ("Zomato team lunch", 480.0, "INR", "EXPENSE"),
        ("Swiggy evening snacks", 220.0, "INR", "EXPENSE"),
        ("BigBasket weekly groceries", 1450.0, "INR", "EXPENSE"),
        ("Uber office commute", 310.0, "INR", "EXPENSE"),
        ("Amazon laptop stand", 1299.0, "INR", "EXPENSE"),
        ("Netflix monthly subscription", 649.0, "INR", "EXPENSE"),
        ("Cloud API tool subscription", 12.0, "USD", "EXPENSE"),
        ("Cafe coffee & pastry", 290.0, "INR", "EXPENSE"),
        ("Airtel broadband bill", 999.0, "INR", "EXPENSE"),
    ]

    for month_offset in range(2, -1, -1):
        month_anchor = (today.replace(day=1) - timedelta(days=month_offset * 28)).replace(day=1)
        # Salary credit on the 1st of each month
        add_transaction(
            tx_date=month_anchor,
            description="Monthly Salary Credit",
            amount=75000.0,
            currency="INR",
            base_currency=base_currency,
            tx_type="INCOME",
            category="Income",
            source="manual",
        )
        # Monthly rent on the 5th
        add_transaction(
            tx_date=month_anchor.replace(day=5),
            description="Apartment Rent",
            amount=18000.0,
            currency="INR",
            base_currency=base_currency,
            tx_type="EXPENSE",
            category="Housing & Bills",
            source="recurring",
        )
        # Random daily/weekly expenses
        for i in range(10):
            desc, amt, curr, tx_type = rng.choice(sample_expenses)
            day_num = min(27, 2 + i * 2)
            jitter = round(amt * rng.uniform(0.85, 1.25), 2)
            add_transaction(
                tx_date=month_anchor.replace(day=day_num),
                description=desc,
                amount=jitter,
                currency=curr,
                base_currency=base_currency,
                tx_type=tx_type,
                source="manual",
            )

    upsert_budget("Food & Dining", 3500.0, "INR")
    upsert_budget("Groceries", 5000.0, "INR")
    upsert_budget("Transport", 2500.0, "INR")
    upsert_budget("Shopping", 4000.0, "INR")
    upsert_budget("Housing & Bills", 20000.0, "INR")

    add_recurring_rule(
        description="Monthly Rent",
        category="Housing & Bills",
        tx_type="EXPENSE",
        amount=18000.0,
        currency="INR",
        frequency="monthly",
        next_run=today + timedelta(days=15),
    )
    add_recurring_rule(
        description="Spotify Duo Plan",
        category="Entertainment",
        tx_type="EXPENSE",
        amount=179.0,
        currency="INR",
        frequency="monthly",
        next_run=today + timedelta(days=5),
    )


if __name__ == "__main__":
    seed_sample_data()
    print("Sample data generated successfully in data/expenses.db.")