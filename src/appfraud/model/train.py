"""Rules baseline, L2 logistic regression, and LightGBM."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from appfraud.config import COP_FEATURE_COLUMNS, FEATURE_COLUMNS
from appfraud.data.features import feature_matrix


def rules_raw_score(frame: pd.DataFrame) -> np.ndarray:
    """Hand-written score. Higher means more reason to intervene.

    This is the sort of first-line control a fraud team might ship before a
    model. It does not use the name-similarity interaction, so invoice-style
    lookalikes are largely invisible to it.
    """
    score = (
        1.2 * frame["is_new_payee"].to_numpy(dtype=float)
        + 1.5 * frame["cop_no_match"].to_numpy(dtype=float)
        + 0.7 * frame["cop_close_match"].to_numpy(dtype=float)
        + 1.0 * (frame["amount_zscore"].to_numpy(dtype=float) > 2).astype(float)
        + 0.6 * (frame["amount_to_median_ratio"].to_numpy(dtype=float) > 5).astype(float)
        + 0.5 * frame["is_night"].to_numpy(dtype=float)
        + 0.4 * (frame["txn_count_24h"].to_numpy(dtype=float) >= 3).astype(float)
        + 0.4 * (frame["account_age_days"].to_numpy(dtype=float) < 30).astype(float)
        + 0.5 * (frame["amount_to_balance"].to_numpy(dtype=float) > 0.6).astype(float)
        - 0.8 * frame["is_known_biller"].to_numpy(dtype=float)
    )
    return np.clip(score, 0.0, None)


class PlattCalibrator:
    """Logistic map from a raw score to a probability, fit on a later time slice."""

    def __init__(self) -> None:
        self.model: LogisticRegression | None = None
        self.constant: float = 0.0

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
        raw = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        labels = np.asarray(y_true).astype(int)
        if len(np.unique(labels)) < 2:
            self.model = None
            self.constant = float(labels.mean()) if len(labels) else 0.0
            return self
        self.model = LogisticRegression(max_iter=500)
        self.model.fit(raw, labels)
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        if self.model is None:
            return np.full(shape=(len(raw),), fill_value=self.constant, dtype=float)
        return self.model.predict_proba(raw)[:, 1]


def fit_isotonic(raw_scores: np.ndarray, y_true: np.ndarray) -> IsotonicRegression | None:
    raw = np.asarray(raw_scores, dtype=float)
    labels = np.asarray(y_true).astype(int)
    if len(np.unique(labels)) < 2 or len(np.unique(raw)) < 3:
        return None
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(raw, labels)
    return model


def train_logistic(train: pd.DataFrame) -> Pipeline:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=500, class_weight="balanced"),
            ),
        ]
    )
    pipeline.fit(feature_matrix(train), train["is_scam"].astype(int).to_numpy())
    return pipeline


def _lgbm_params(n_estimators: int, fast: bool) -> dict:
    # No scale_pos_weight. With a roughly 2% positive rate that weight made
    # average precision peak at the first tree and early stopping kept a stump.
    # Platt scaling on a later window is what turns the scores into probabilities.
    return {
        "objective": "binary",
        "learning_rate": 0.08 if fast else 0.05,
        "num_leaves": 31,
        "min_child_samples": 15 if fast else 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
        "n_estimators": n_estimators,
    }


def train_lightgbm(
    fit: pd.DataFrame,
    early: pd.DataFrame,
    train: pd.DataFrame,
    *,
    fast: bool = False,
    feature_columns: list[str] | None = None,
) -> tuple[LGBMClassifier, int]:
    """Pick the tree count on a later slice of train, then refit on all of train.

    The calibration window is not used here.
    """
    columns = feature_columns or FEATURE_COLUMNS
    y_fit = fit["is_scam"].astype(int).to_numpy()
    y_early = early["is_scam"].astype(int).to_numpy()
    budget = 50 if fast else 400
    exploratory = LGBMClassifier(**_lgbm_params(budget, fast))
    exploratory.fit(
        fit.loc[:, columns].astype(float),
        y_fit,
        eval_X=early.loc[:, columns].astype(float),
        eval_y=y_early,
        eval_metric="average_precision",
        callbacks=[
            early_stopping(stopping_rounds=15 if fast else 40, verbose=False),
            log_evaluation(period=0),
        ],
    )
    best = int(exploratory.best_iteration_ or budget)
    best = max(1, min(best, budget))
    y_train = train["is_scam"].astype(int).to_numpy()
    final = LGBMClassifier(**_lgbm_params(best, fast))
    final.fit(train.loc[:, columns].astype(float), y_train)
    return final, best


def train_typology(
    train: pd.DataFrame,
    *,
    min_support: int = 8,
) -> tuple[StandardScaler, LogisticRegression, list[str]] | None:
    """Multinomial model of scam typology, fit only on scam rows in train."""
    scam = train[train["is_scam"].astype(int) == 1]
    counts = scam["typology"].value_counts()
    keep = [label for label, count in counts.items() if int(count) >= min_support and label != "none"]
    scam = scam[scam["typology"].isin(keep)]
    if scam["typology"].nunique() < 2:
        return None
    scaler = StandardScaler()
    matrix = scaler.fit_transform(feature_matrix(scam))
    model = LogisticRegression(max_iter=600, class_weight="balanced")
    labels = scam["typology"].astype(str).to_numpy()
    model.fit(matrix, labels)
    return scaler, model, [str(label) for label in model.classes_]


def ablation_feature_columns() -> list[str]:
    return [column for column in FEATURE_COLUMNS if column not in COP_FEATURE_COLUMNS]
