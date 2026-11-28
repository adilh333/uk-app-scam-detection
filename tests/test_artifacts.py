"""Checks against the committed training run.

These tests fail if artifacts/metrics.json drifts from artifacts/test_predictions.csv,
or if the deployed scorer disagrees with a recorded example.
"""

import json

import pandas as pd

from appfraud.config import REPO_ROOT, artifact_dir
from appfraud.model.evaluate import average_precision
from appfraud.scoring import load_runtime, score_payment

BILL = {
    "amount_gbp": 86.0,
    "timestamp": "2025-03-04 11:20:00",
    "account_open_date": "2021-06-01",
    "cop_result": "match",
    "is_new_payee": 0,
    "on_beneficiary_list": 1,
    "prior_payments_to_payee": 14,
    "customer_median_amount": 82.0,
    "customer_amount_std": 12.0,
    "customer_prior_txn_count": 60,
    "txn_count_1h": 0,
    "txn_count_24h": 0,
    "txn_count_7d": 2,
    "amount_sum_24h": 0.0,
    "days_since_prev_txn": 6.0,
    "payee_prior_payers": 800,
    "max_name_similarity": 0.98,
    "is_micro_business": 0,
    "is_known_biller": 1,
    "balance_before_gbp": 2400.0,
}


def test_recorded_pr_auc_matches_saved_scores():
    directory = artifact_dir()
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    predicted = pd.read_csv(directory / "test_predictions.csv")
    for name, column in (
        ("rules", "score_raw_rules"),
        ("logistic", "score_raw_logistic"),
        ("lightgbm", "score_raw_lightgbm"),
    ):
        recomputed = average_precision(predicted["is_scam"].to_numpy(), predicted[column].to_numpy())
        assert abs(recomputed - metrics["models"][name]["pr_auc"]) < 1e-9
    assert metrics["data"]["source"] == "synthetic_paysim_schema"
    assert (REPO_ROOT / "reports" / "model_report.md").exists()


def test_saved_bill_is_allowed_and_recorded_hold_rescores():
    runtime = load_runtime()
    bill = score_payment(runtime, BILL)
    assert bill.decision == "allow"
    assert bill.warning_text is None

    metrics = json.loads((artifact_dir() / "metrics.json").read_text(encoding="utf-8"))
    example = next(row for row in metrics["examples"] if row["decision"] == "hold" and row["is_scam"] == 1)
    queue = pd.read_csv(artifact_dir() / "test_queue.csv")
    row = queue.loc[queue["txn_id"] == example["txn_id"]].iloc[0]
    parts = BILL.copy()
    for column in BILL:
        value = row[column]
        if pd.isna(value):
            value = 0
        parts[column] = value
    scored = score_payment(runtime, parts)
    assert scored.decision == "hold"
    assert scored.warning_text is not None
    assert "this is a scam" not in scored.warning_text.lower()
    assert abs(scored.risk_score - example["risk_score"]) < 1e-4
