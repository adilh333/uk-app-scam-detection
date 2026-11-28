"""Point-in-time features for a Faster Payments-style payment stream.

History aggregates use only rows strictly earlier than the current payment.
`derive_model_features` is the shared formula for batch rows and for the
live `/score` request, which is expected to supply those aggregates from a
feature store.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from appfraud.config import (
    COP_RESULTS,
    DAYS_SINCE_CAP,
    DEFAULT_MEDIAN_GBP,
    FEATURE_COLUMNS,
    THIN_HISTORY_MIN_PAYMENTS,
)

REQUIRED_COLUMNS = (
    "seq",
    "timestamp",
    "customer_id",
    "payee_id",
    "payee_name",
    "amount_gbp",
    "cop_result",
    "account_open_date",
    "is_micro_business",
    "is_known_biller",
    "on_beneficiary_list",
    "beneficiary_names",
    "balance_before_gbp",
)


def _trigrams(text: str) -> frozenset[str]:
    cleaned = "".join(ch for ch in text.lower() if ch.isalnum() or ch == " ")
    padded = f"  {cleaned}  "
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    if overlap == 0:
        return 0.0
    return overlap / (len(left) + len(right) - overlap)


def _add_payee_prior_payers(frame: pd.DataFrame) -> pd.DataFrame:
    counts = np.zeros(len(frame), dtype=np.int32)
    seen: dict[str, set[str]] = {}
    payees = frame["payee_id"].to_numpy()
    customers = frame["customer_id"].to_numpy()
    for i in range(len(frame)):
        payee = str(payees[i])
        customer = str(customers[i])
        payers = seen.get(payee)
        if payers is None:
            counts[i] = 0
            seen[payee] = {customer}
        else:
            counts[i] = len(payers)
            payers.add(customer)
    out = frame.copy()
    out["payee_prior_payers"] = counts
    return out


def _add_customer_history(frame: pd.DataFrame) -> pd.DataFrame:
    n = len(frame)
    prior_count = np.zeros(n, dtype=np.int32)
    prior_to_payee = np.zeros(n, dtype=np.int32)
    median = np.full(n, np.nan)
    std = np.full(n, np.nan)
    count_1h = np.zeros(n, dtype=np.int32)
    count_24h = np.zeros(n, dtype=np.int32)
    count_7d = np.zeros(n, dtype=np.int32)
    sum_24h = np.zeros(n, dtype=np.float64)
    days_since = np.full(n, DAYS_SINCE_CAP)
    is_new = np.zeros(n, dtype=np.int32)

    customers = frame["customer_id"].to_numpy()
    payees = frame["payee_id"].to_numpy()
    amounts = frame["amount_gbp"].to_numpy(dtype=float)
    on_list = frame["on_beneficiary_list"].to_numpy(dtype=bool)
    times = frame["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64) // 10**9

    # Stable sort keeps time order inside each customer.
    order = np.argsort(customers, kind="mergesort")
    cust_sorted = customers[order]
    cuts = np.flatnonzero(cust_sorted[1:] != cust_sorted[:-1]) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(order)]

    for start, end in zip(starts, ends, strict=True):
        ix = order[start:end]
        am = amounts[ix]
        tm = times[ix]
        py = payees[ix]
        listed = on_list[ix]
        payee_counts: dict[str, int] = {}
        prev_amounts: list[float] = []
        left_1h = 0
        left_24h = 0
        left_7d = 0
        running_24h = 0.0
        for j in range(len(ix)):
            t = int(tm[j])
            while left_1h < j and t - int(tm[left_1h]) > 3600:
                left_1h += 1
            while left_24h < j and t - int(tm[left_24h]) > 86400:
                running_24h -= float(am[left_24h])
                left_24h += 1
            while left_7d < j and t - int(tm[left_7d]) > 7 * 86400:
                left_7d += 1
            i = int(ix[j])
            count_1h[i] = j - left_1h
            count_24h[i] = j - left_24h
            count_7d[i] = j - left_7d
            sum_24h[i] = max(0.0, running_24h)
            n_prev = len(prev_amounts)
            prior_count[i] = n_prev
            if n_prev:
                days_since[i] = min(DAYS_SINCE_CAP, (t - int(tm[j - 1])) / 86400.0)
                arr = np.asarray(prev_amounts, dtype=float)
                median[i] = float(np.median(arr))
                if n_prev >= 2:
                    std[i] = float(np.std(arr))
            pcount = payee_counts.get(str(py[j]), 0)
            prior_to_payee[i] = pcount
            is_new[i] = int(pcount == 0 and not bool(listed[j]))
            payee_counts[str(py[j])] = pcount + 1
            prev_amounts.append(float(am[j]))
            running_24h += float(am[j])

    out = frame.copy()
    out["customer_prior_txn_count"] = prior_count
    out["prior_payments_to_payee"] = prior_to_payee
    out["customer_median_amount"] = median
    out["customer_amount_std"] = std
    out["txn_count_1h"] = count_1h
    out["txn_count_24h"] = count_24h
    out["txn_count_7d"] = count_7d
    out["amount_sum_24h"] = sum_24h
    out["days_since_prev_txn"] = days_since
    out["is_new_payee"] = is_new
    return out


def _add_name_similarity(frame: pd.DataFrame) -> pd.DataFrame:
    cache: dict[str, list[frozenset[str]]] = {}
    sims = np.zeros(len(frame), dtype=float)
    names = frame["payee_name"].to_numpy()
    customers = frame["customer_id"].to_numpy()
    beneficiaries = frame["beneficiary_names"].to_numpy()
    for i in range(len(frame)):
        customer = str(customers[i])
        grams = cache.get(customer)
        if grams is None:
            grams = [_trigrams(part) for part in str(beneficiaries[i]).split("|") if part.strip()]
            cache[customer] = grams
        name_grams = _trigrams(str(names[i]))
        best = 0.0
        for beneficiary in grams:
            best = max(best, _jaccard(name_grams, beneficiary))
        sims[i] = best
    out = frame.copy()
    out["max_name_similarity"] = sims
    return out


def derive_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the model columns from raw fields plus history aggregates.

    Median and z-score are treated as missing when the customer has fewer
    than three prior payments. The fallback median is a fixed constant.
    Standard deviation is the population standard deviation (divide by n).
    """
    missing = [
        col
        for col in (
            "amount_gbp",
            "timestamp",
            "account_open_date",
            "cop_result",
            "is_new_payee",
            "on_beneficiary_list",
            "prior_payments_to_payee",
            "customer_median_amount",
            "customer_amount_std",
            "customer_prior_txn_count",
            "txn_count_1h",
            "txn_count_24h",
            "txn_count_7d",
            "amount_sum_24h",
            "days_since_prev_txn",
            "payee_prior_payers",
            "max_name_similarity",
            "is_micro_business",
            "is_known_biller",
            "balance_before_gbp",
        )
        if col not in frame.columns
    ]
    if missing:
        raise ValueError(f"missing columns for feature derivation: {missing}")

    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["account_open_date"] = pd.to_datetime(out["account_open_date"])
    cop = out["cop_result"].astype(str)
    unknown = sorted(set(cop.unique()) - set(COP_RESULTS))
    if unknown:
        raise ValueError(f"cop_result must be one of {COP_RESULTS}, got {unknown}")

    amount = out["amount_gbp"].astype(float).clip(lower=0.01)
    n_prior = out["customer_prior_txn_count"].astype(int)
    median = out["customer_median_amount"].astype(float)
    std = out["customer_amount_std"].astype(float)
    reliable = n_prior >= THIN_HISTORY_MIN_PAYMENTS
    usable_median = reliable & median.gt(0)
    ratio = pd.Series(1.0, index=out.index, dtype=float)
    ratio.loc[usable_median] = (amount.loc[usable_median] / median.loc[usable_median]).clip(0, 50)

    usable_std = usable_median & std.ge(1.0)
    zscore = pd.Series(0.0, index=out.index, dtype=float)
    zscore.loc[usable_std] = (
        (amount.loc[usable_std] - median.loc[usable_std]) / std.loc[usable_std]
    ).clip(-5, 8)

    sum_ratio = pd.Series(0.0, index=out.index, dtype=float)
    sum_ratio.loc[usable_median] = (
        out.loc[usable_median, "amount_sum_24h"].astype(float) / median.loc[usable_median]
    ).clip(0, 80)

    logged_median = pd.Series(math.log(DEFAULT_MEDIAN_GBP), index=out.index, dtype=float)
    has_median = n_prior.ge(1) & median.gt(0)
    logged_median.loc[has_median] = np.log(median.loc[has_median].astype(float))

    balance = out["balance_before_gbp"].astype(float).clip(lower=0)
    amount_to_balance = (amount / balance.clip(lower=1.0)).clip(0, 5)

    hour = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    age_days = (out["timestamp"] - out["account_open_date"]).dt.total_seconds() / 86400.0
    is_new = out["is_new_payee"].astype(int).clip(0, 1)

    out["log_amount"] = np.log(amount)
    out["account_age_days"] = age_days.clip(lower=0).astype(float)
    out["is_new_payee"] = is_new
    out["on_beneficiary_list"] = out["on_beneficiary_list"].astype(int).clip(0, 1)
    out["prior_payments_to_payee"] = out["prior_payments_to_payee"].astype(int).clip(lower=0)
    out["amount_to_median_ratio"] = ratio.astype(float)
    out["amount_zscore"] = zscore.astype(float)
    out["thin_history"] = (n_prior < THIN_HISTORY_MIN_PAYMENTS).astype(int)
    out["txn_count_1h"] = out["txn_count_1h"].astype(int).clip(lower=0)
    out["txn_count_24h"] = out["txn_count_24h"].astype(int).clip(lower=0)
    out["txn_count_7d"] = out["txn_count_7d"].astype(int).clip(lower=0)
    out["amount_sum_24h_to_median"] = sum_ratio.astype(float)
    out["is_night"] = ((out["timestamp"].dt.hour >= 22) | (out["timestamp"].dt.hour < 6)).astype(int)
    out["is_weekend"] = (out["timestamp"].dt.day_of_week >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["days_since_prev_txn"] = out["days_since_prev_txn"].astype(float).clip(0, DAYS_SINCE_CAP)
    out["log_payee_prior_payers"] = np.log1p(out["payee_prior_payers"].astype(float).clip(lower=0))
    out["customer_prior_txn_count"] = n_prior.clip(lower=0)
    out["max_name_similarity"] = out["max_name_similarity"].astype(float).clip(0, 1)
    out["new_payee_name_similarity"] = out["max_name_similarity"] * is_new
    out["log_amount_x_new_payee"] = out["log_amount"] * is_new
    out["cop_close_match"] = (cop == "close_match").astype(int)
    out["cop_no_match"] = (cop == "no_match").astype(int)
    out["is_micro_business"] = out["is_micro_business"].astype(int).clip(0, 1)
    out["is_known_biller"] = out["is_known_biller"].astype(int).clip(0, 1)
    out["log_customer_median_amount"] = logged_median.astype(float)
    out["amount_to_balance"] = amount_to_balance.astype(float)
    return out


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by time and attach leakage-safe features."""
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    ordered = frame.sort_values(["timestamp", "seq"]).reset_index(drop=True)
    ordered = _add_payee_prior_payers(ordered)
    ordered = _add_customer_history(ordered)
    ordered = _add_name_similarity(ordered)
    return derive_model_features(ordered)


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"missing model features: {missing}")
    matrix = frame.loc[:, FEATURE_COLUMNS].astype(float)
    if matrix.isna().any().any():
        bad = matrix.columns[matrix.isna().any()].tolist()
        raise ValueError(f"NaNs in model features: {bad}")
    return matrix
