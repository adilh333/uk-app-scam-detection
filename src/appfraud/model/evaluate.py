"""Ranking metrics, false-positive operating points, and illustrative cost."""

from __future__ import annotations

import numpy as np

from appfraud.config import (
    COST_HOLD_GBP,
    COST_WARN_GBP,
    P_STOP_HOLD,
    P_STOP_WARN,
    REIMBURSEMENT_CAP_GBP,
    REIMBURSEMENT_RATE,
    SENDING_PSP_SHARE,
)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import brier_score_loss

    return float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    if len(y_true) == 0 or k <= 0:
        return float("nan")
    k = min(int(k), len(y_true))
    chosen = np.argsort(-scores, kind="mergesort")[:k]
    return float(y_true[chosen].mean())


def threshold_for_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> dict[str, float]:
    """Lowest threshold whose realised FPR is still within the budget.

    Ties are taken together. If the highest score is already over the budget,
    the threshold sits above every score and recall is zero.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    if n_neg == 0 or n_pos == 0 or len(y_true) == 0:
        return {"threshold": 1.0, "recall": 0.0, "fpr": 0.0, "precision": 0.0}

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = scores[order]
    tp = 0
    fp = 0
    best: dict[str, float] | None = None
    i = 0
    n = len(y_sorted)
    while i < n:
        threshold = float(scores_sorted[i])
        j = i
        while j < n and scores_sorted[j] == threshold:
            if y_sorted[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        fpr = fp / n_neg
        if fpr <= target_fpr + 1e-12:
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            best = {
                "threshold": threshold,
                "recall": tp / n_pos,
                "fpr": fpr,
                "precision": precision,
            }
            i = j
            continue
        break

    if best is None:
        return {
            "threshold": float(scores_sorted[0] + 1.0),
            "recall": 0.0,
            "fpr": 0.0,
            "precision": 0.0,
        }
    return best


def sending_psp_loss(amount_gbp: np.ndarray) -> np.ndarray:
    """Illustrative expected sending-PSP reimbursement cost if the scam completes.

    88% of in-scope loss reimbursed, of which the sending PSP bears half,
    capped at £85,000 per claim. Ignores the optional £100 excess, the
    gross-negligence exception, and payments outside the PSR scope.
    """
    amount = np.asarray(amount_gbp, dtype=float)
    reimbursed = REIMBURSEMENT_RATE * np.minimum(amount, REIMBURSEMENT_CAP_GBP)
    return SENDING_PSP_SHARE * reimbursed


def expected_cost(y_true: np.ndarray, amount_gbp: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    """Per-payment illustrative cost of an allow / warn / hold policy."""
    y_true = np.asarray(y_true).astype(int)
    decisions = np.asarray(decisions).astype(str)
    loss = sending_psp_loss(amount_gbp)
    cost = np.zeros(len(y_true), dtype=float)
    hold = decisions == "hold"
    warn = decisions == "warn"
    allow = decisions == "allow"
    scam = y_true == 1

    cost[hold] += COST_HOLD_GBP
    cost[warn & ~scam] += COST_WARN_GBP
    cost[hold & scam] += (1.0 - P_STOP_HOLD) * loss[hold & scam]
    cost[warn & scam] += (1.0 - P_STOP_WARN) * loss[warn & scam]
    cost[allow & scam] += loss[allow & scam]
    return cost


def decide(scores: np.ndarray, t_warn: float, t_hold: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if t_warn > t_hold:
        t_warn = t_hold
    decisions = np.full(len(scores), "allow", dtype=object)
    decisions[scores >= t_warn] = "warn"
    decisions[scores >= t_hold] = "hold"
    return decisions


def precision_from_rates(tpr: float, fpr: float, base_rate: float) -> float:
    """Bayes precision if TPR and FPR stayed constant at another base rate."""
    if base_rate <= 0 or tpr < 0 or fpr < 0:
        return float("nan")
    numerator = tpr * base_rate
    denominator = numerator + fpr * (1.0 - base_rate)
    if denominator <= 0:
        return float("nan")
    return float(numerator / denominator)


def classification_counts(y_true: np.ndarray, decisions: np.ndarray, positive: str) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    flagged = np.asarray(decisions) == positive
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / n_pos if n_pos else 0.0,
        "fpr": fp / n_neg if n_neg else 0.0,
        "flagged": int(flagged.sum()),
    }
