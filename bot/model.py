"""The 'AI': a gradient-boosted tree classifier that estimates P(price goes up)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from .features import feature_cols

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def new_model():
    # Shallow trees + strong regularisation: markets are noisy and overfitting is
    # the #1 way trading models fool their owners.
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=20, random_state=42)


def train(ds: pd.DataFrame):
    train_ds = ds.dropna(subset=["target"])
    cols = feature_cols(train_ds)
    m = new_model().fit(train_ds[cols], train_ds["target"].astype(int))
    m.feature_names_ = cols
    return m


def predict(m, rows: pd.DataFrame) -> np.ndarray:
    return m.predict_proba(rows[m.feature_names_])[:, 1]


def save(m):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(m, MODEL_PATH)


def load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model. Run:  python main.py train")
    return joblib.load(MODEL_PATH)


def evaluate(m, ds: pd.DataFrame) -> dict:
    d = ds.dropna(subset=["target"])
    p = predict(m, d)
    y = d["target"].astype(int)
    return {"accuracy": accuracy_score(y, p > 0.5),
            "auc": roc_auc_score(y, p) if y.nunique() > 1 else float("nan"),
            "base_rate_up": y.mean(), "n": len(d)}
