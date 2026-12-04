from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sqlalchemy import select

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "category_nb.joblib"
MIN_LABELED_ROWS = 12
MIN_CONFIDENCE = 0.45

STARTER_EXAMPLES: list[tuple[str, str]] = [
    ("coffee shop latte", "Food & Dining"),
    ("street food dosa lunch", "Food & Dining"),
    ("supermarket fruits milk", "Groceries"),
    ("organic store rice dal", "Groceries"),
    ("auto rickshaw fare", "Transport"),
    ("train ticket booking", "Transport"),
    ("electricity meter payment", "Housing & Bills"),
    ("gas cylinder refill", "Housing & Bills"),
    ("online shoe order", "Shopping"),
    ("clothing store sale", "Shopping"),
    ("movie tickets weekend", "Entertainment"),
    ("music streaming plan", "Entertainment"),
    ("client invoice payment", "Income"),
    ("tax refund credit", "Income"),
]


def _load_labeled_descriptions() -> pd.DataFrame:
    # Imported here to avoid circular imports with src.tracker_engine
    from src.tracker_engine import SessionLocal, Transaction

    with SessionLocal() as db:
        rows = (
            db.execute(
                select(Transaction.description, Transaction.category).where(
                    Transaction.category.is_not(None),
                    Transaction.category != "Uncategorized",
                    Transaction.description != "",
                )
            )
            .all()
        )
    return pd.DataFrame(rows, columns=["description", "category"])


def train_category_model() -> dict[str, Any]:
    db_df = _load_labeled_descriptions()
    starter_df = pd.DataFrame(STARTER_EXAMPLES, columns=["description", "category"])

    if len(db_df) >= MIN_LABELED_ROWS and db_df["category"].nunique() >= 2:
        train_df = pd.concat([starter_df, db_df], ignore_index=True)
        source_mode = f"db+starter ({len(db_df)} DB rows)"
    else:
        train_df = starter_df
        source_mode = f"starter ({len(starter_df)} rows)"

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    pipeline.fit(train_df["description"], train_df["category"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    return {
        "status": "trained",
        "mode": source_mode,
        "samples": len(train_df),
        "classes": len(pipeline.classes_),
    }


def load_category_model() -> Pipeline | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict_category_ml(description: str, min_confidence: float = MIN_CONFIDENCE) -> str | None:
    clean_desc = (description or "").strip()
    if not clean_desc:
        return None

    model = load_category_model()
    if model is None:
        train_category_model()
        model = load_category_model()
    if model is None:
        return None

    probs = model.predict_proba([clean_desc])[0]
    best_idx = int(probs.argmax())
    best_prob = float(probs[best_idx])

    if best_prob >= min_confidence:
        return str(model.classes_[best_idx])
    return None