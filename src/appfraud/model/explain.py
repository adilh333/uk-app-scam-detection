"""SHAP reasons in plain English.

Positive SHAP on the positive class pushes the score up. Descriptions follow
the feature value, and fall back to a cautious sentence when the sign and the
value disagree (usually an interaction).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def positive_class_shap(shap_values: object) -> np.ndarray:
    """Return an (n, features) array of SHAP values for the positive class."""
    values = shap_values
    if isinstance(values, list):
        values = values[1] if len(values) == 2 else values[-1]
    if hasattr(values, "values"):
        values = values.values
    array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[-1] == 2:
            array = array[:, :, 1]
        elif array.shape[0] == 2:
            array = array[1]
    if array.ndim != 2:
        raise ValueError(f"unexpected SHAP shape {array.shape}")
    return array


def describe_reason(feature: str, value: float, direction: str) -> str:
    up = direction == "increases_risk"
    if feature == "cop_no_match":
        if value >= 0.5 and up:
            return "Confirmation of Payee found no match on the account name."
        if value < 0.5 and not up:
            return "Confirmation of Payee matched the account name."
    elif feature == "cop_close_match":
        if value >= 0.5 and up:
            return "Confirmation of Payee returned a close match, not an exact match."
        if value < 0.5 and not up:
            return "Confirmation of Payee did not return a close match."
    elif feature == "is_new_payee":
        if value >= 0.5 and up:
            return "You have not paid this account before."
        if value < 0.5 and not up:
            return "You have paid this account before, or it is already saved."
    elif feature == "on_beneficiary_list":
        if value >= 0.5 and not up:
            return "This payee is already on your saved list."
        if value >= 0.5 and up:
            return "Saved-payee status is contributing to the score."
        if value < 0.5 and up:
            return "This payee is not on your saved list."
    elif feature == "is_known_biller":
        if value >= 0.5 and not up:
            return "This payee is a known biller."
        if value < 0.5 and up:
            return "This payee is not a known biller."
    elif feature == "is_night":
        if value >= 0.5 and up:
            return "The payment is being made late at night."
        if value < 0.5 and not up:
            return "The payment is being made during the day."
    elif feature == "is_weekend":
        if value >= 0.5 and up:
            return "The payment is being made at the weekend."
    elif feature == "thin_history":
        if value >= 0.5 and up:
            return "There is very little payment history on the account so far."
    elif feature == "is_micro_business":
        if value >= 0.5:
            return "The account is a small business account, which changes what a typical payment looks like."
    elif feature == "amount_to_median_ratio":
        if up and value >= 2:
            return f"The amount is about {value:.0f} times your typical payment."
        if not up and value <= 1.5:
            return "The amount is in line with your typical payment."
    elif feature == "amount_zscore":
        if up and value >= 2:
            return "The amount is high compared with the spread of your recent payments."
    elif feature == "amount_to_balance":
        if up and value >= 0.6:
            return "This payment would use most of the money in the account."
    elif feature == "log_amount":
        if up:
            return "The amount itself is adding to the score."
    elif feature == "log_amount_x_new_payee":
        if up and value > 0:
            return "A payment of this size to a new payee is adding to the score."
        if not up:
            return "This is not a large payment to a new payee, which lowers the score."
    elif feature == "max_name_similarity":
        if up and value >= 0.75:
            return "The name is very similar to a payee you already have saved."
        if up:
            return "The name on this payment is adding to the score."
        if value >= 0.75:
            return "The name matches a payee you already have saved, which lowers the score."
    elif feature == "new_payee_name_similarity":
        if up and value >= 0.6:
            return (
                "The name is similar to a saved payee, but the account itself is new. "
                "That is a pattern seen in invoice and mandate scams."
            )
    elif feature == "txn_count_24h":
        if up and value >= 3:
            return f"You have already made {int(value)} payments in the last 24 hours."
    elif feature == "txn_count_1h":
        if up and value >= 2:
            return f"You have already made {int(value)} other payments in the last hour."
    elif feature == "txn_count_7d":
        if up and value >= 8:
            return "You have made more payments than usual over the last week."
    elif feature == "amount_sum_24h_to_median":
        if up and value >= 3:
            return "Today's payments add up to much more than a typical payment."
    elif feature == "account_age_days":
        if up and value < 60:
            return f"The account was opened only {int(value)} days ago."
        if not up and value >= 365:
            return "The account has been open for a long time."
    elif feature == "prior_payments_to_payee":
        if up and value <= 1:
            return "You have little or no history of paying this account."
        if not up and value >= 3:
            return f"You have paid this account {int(value)} times before."
    elif feature == "log_payee_prior_payers":
        if up:
            return "A lot of different customers have paid this account."
    elif feature == "customer_prior_txn_count":
        if up and value < 5:
            return "The account has very few past payments to compare this with."
    elif feature == "days_since_prev_txn":
        if up and value >= 20:
            return "It has been a while since the last payment on this account."
    elif feature == "log_customer_median_amount":
        if up:
            return "Your usual payment size is part of why this one stands out."
    elif feature in {"hour_sin", "hour_cos"}:
        if up:
            return "The time of day is adding to the score."

    label = feature.replace("_", " ")
    if up:
        return f"The model treated {label} as adding risk."
    return f"The model treated {label} as reducing risk."


def reasons_from_shap(
    feature_names: list[str],
    shap_row: np.ndarray,
    values: pd.Series,
    limit: int = 4,
) -> list[dict]:
    order = np.argsort(-np.abs(shap_row))
    reasons: list[dict] = []
    for idx in order[:limit]:
        feature = feature_names[int(idx)]
        shap_value = float(shap_row[int(idx)])
        direction = "increases_risk" if shap_value > 0 else "decreases_risk"
        value = float(values[feature])
        reasons.append(
            {
                "feature": feature,
                "value": value,
                "shap_value": shap_value,
                "direction": direction,
                "text": describe_reason(feature, value, direction),
            }
        )
    return reasons
