"""Constants shared by training, scoring, and the written report.

Cost figures used at decision time mix two different kinds of number:

* the £85,000 cap, the 50% sending-PSP share, and the 88% in-scope
  reimbursement rate are taken from published PSR / UK Finance sources
  (see the README);
* the review cost, warning cost, and the chance that a hold or a warning
  actually stops the payment are planning assumptions, not measured rates.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_VERSION = "0.1.0"
WINDOW_START = "2025-01-06"
DEFAULT_SEED = 42

# Population moments used only when a customer has no usable history.
# Fixed constants, not fit on the sample, so they do not leak future rows.
DEFAULT_MEDIAN_GBP = 75.0
DEFAULT_STD_GBP = 40.0
THIN_HISTORY_MIN_PAYMENTS = 3
DAYS_SINCE_CAP = 30.0

REIMBURSEMENT_CAP_GBP = 85_000.0
# UK Finance Annual Fraud Report 2026: 88% of in-scope APP losses were
# reimbursed in the first year of the PSR rules.
REIMBURSEMENT_RATE = 0.88
# PSR: receiving PSP pays the sending PSP 50% of the reimbursement.
SENDING_PSP_SHARE = 0.50

# Illustrative operating assumptions for threshold selection. Not a bank's cost model.
COST_HOLD_GBP = 20.0
COST_WARN_GBP = 1.50
P_STOP_HOLD = 0.80
P_STOP_WARN = 0.20

FPR_HOLD = 0.005
FPR_WARN = 0.02
# Arithmetic illustration only. This is not a measured Faster Payments base rate.
HYPOTHETICAL_BASE_RATE = 0.0005

TYPICAL_TYPOLOGIES = (
    "purchase",
    "investment",
    "romance",
    "impersonation_police_bank",
    "impersonation_other",
    "invoice_mandate",
    "ceo",
    "advance_fee",
)

# Scenario counts (episodes, not payments). Investment and romance episodes
# contain several payments. The mix is enriched for rarer UK Finance categories
# so each class has enough rows to estimate; it is not the published case mix.
DEFAULT_SCENARIO_QUOTAS: dict[str, int] = {
    "purchase": 420,
    "advance_fee": 200,
    "investment": 80,
    "romance": 60,
    "impersonation_police_bank": 130,
    "impersonation_other": 120,
    "invoice_mandate": 150,
    "ceo": 70,
}

# Simulated Confirmation of Payee draws, conditional on the scenario that
# created the payment. These are not observed CoP outcomes.
COP_DISTRIBUTIONS: dict[str, list[tuple[str, float]]] = {
    # Known payees are usually an exact match. New payees, including a lot of
    # ordinary one-off payments, are noisier because people mistype names.
    # Purchase, investment and romance scams often use an account whose name
    # matches the story the victim was told, so they share the new-payee draw.
    "legit_known": [("match", 0.95), ("close_match", 0.04), ("no_match", 0.01)],
    "legit_new": [("match", 0.80), ("close_match", 0.13), ("no_match", 0.07)],
    "purchase": [("match", 0.80), ("close_match", 0.13), ("no_match", 0.07)],
    "investment": [("match", 0.80), ("close_match", 0.13), ("no_match", 0.07)],
    "romance": [("match", 0.82), ("close_match", 0.12), ("no_match", 0.06)],
    "impersonation_police_bank": [("match", 0.42), ("close_match", 0.33), ("no_match", 0.25)],
    "impersonation_other": [("match", 0.50), ("close_match", 0.30), ("no_match", 0.20)],
    "invoice_mandate": [("match", 0.30), ("close_match", 0.48), ("no_match", 0.22)],
    "ceo": [("match", 0.38), ("close_match", 0.34), ("no_match", 0.28)],
    "advance_fee": [("match", 0.62), ("close_match", 0.22), ("no_match", 0.16)],
}

COP_RESULTS = ("match", "close_match", "no_match")

FEATURE_COLUMNS: list[str] = [
    "log_amount",
    "account_age_days",
    "is_new_payee",
    "on_beneficiary_list",
    "prior_payments_to_payee",
    "amount_to_median_ratio",
    "amount_zscore",
    "thin_history",
    "txn_count_1h",
    "txn_count_24h",
    "txn_count_7d",
    "amount_sum_24h_to_median",
    "is_night",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "days_since_prev_txn",
    "log_payee_prior_payers",
    "customer_prior_txn_count",
    "max_name_similarity",
    "new_payee_name_similarity",
    "log_amount_x_new_payee",
    "cop_close_match",
    "cop_no_match",
    "is_micro_business",
    "is_known_biller",
    "log_customer_median_amount",
    "amount_to_balance",
]

COP_FEATURE_COLUMNS = ("cop_close_match", "cop_no_match")

PAYSIM_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def artifact_dir() -> Path:
    override = os.environ.get("APPFRAUD_ARTIFACTS")
    if override:
        return Path(override)
    return REPO_ROOT / "artifacts"
