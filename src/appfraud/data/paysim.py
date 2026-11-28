"""Load a PaySim extract and overlay a documented APP labelling.

The overlay exists so a Kaggle PaySim file can run through the same feature
code. It does not turn PaySim fraud into real APP fraud. Published metrics in
this repo come from ``generate_dataset``, not from this overlay, unless you
pass a file to the pipeline yourself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from appfraud.config import COP_DISTRIBUTIONS, PAYSIM_COLUMNS, TYPICAL_TYPOLOGIES, WINDOW_START
from appfraud.data.accounts import sort_code_and_account
from appfraud.data.generate import _person_name, mutate_name

_OVERLAY_WEIGHTS = np.array([0.34, 0.08, 0.06, 0.12, 0.12, 0.14, 0.04, 0.10], dtype=float)
_OVERLAY_WEIGHTS /= _OVERLAY_WEIGHTS.sum()


def load_paysim_csv(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in PAYSIM_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"PaySim file is missing columns: {missing}")
    pushes = frame[frame["type"].isin(["PAYMENT", "TRANSFER"])].copy()
    if pushes.empty:
        raise ValueError("PaySim file has no PAYMENT or TRANSFER rows")
    return pushes.reset_index(drop=True)


def overlay_paysim_as_fps(paysim: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Attach synthetic UK fields. Amounts stay in PaySim units.

    ``isFraud`` is copied to ``is_scam`` so the column exists. Typology and
    Confirmation of Payee are then simulated. Do not describe the result as
    GBP or as observed APP labels.
    """
    required = ("step", "type", "amount", "nameOrig", "nameDest", "isFraud", "oldbalanceOrg")
    missing = [column for column in required if column not in paysim.columns]
    if missing:
        raise ValueError(f"PaySim frame is missing columns: {missing}")

    rng = np.random.default_rng(seed)
    frame = paysim.reset_index(drop=True).copy()
    start = pd.Timestamp(WINDOW_START)
    n = len(frame)
    names = [_person_name(rng) for _ in range(n)]
    beneficiaries = [
        "|".join(_person_name(rng) for _ in range(3)) for _ in range(n)
    ]
    is_scam = frame["isFraud"].astype(int).to_numpy()
    typology = np.array(["none"] * n, dtype=object)
    cop = np.empty(n, dtype=object)
    fraud_idx = np.flatnonzero(is_scam == 1)
    drawn = rng.choice(np.array(TYPICAL_TYPOLOGIES, dtype=object), size=len(fraud_idx), p=_OVERLAY_WEIGHTS)
    for idx, label in zip(fraud_idx, drawn, strict=True):
        typology[idx] = str(label)
        if label == "invoice_mandate":
            base = beneficiaries[idx].split("|")[0]
            names[idx] = mutate_name(base, rng)

    for i in range(n):
        kind = str(typology[i]) if is_scam[i] == 1 else "legit_known"
        pairs = COP_DISTRIBUTIONS[kind]
        labels = [label for label, _ in pairs]
        weights = np.array([weight for _, weight in pairs], dtype=float)
        weights = weights / weights.sum()
        cop[i] = str(rng.choice(np.array(labels, dtype=object), p=weights))

    out = pd.DataFrame(
        {
            "seq": np.arange(1, n + 1),
            "txn_id": [f"P{i:08d}" for i in range(1, n + 1)],
            "timestamp": start + pd.to_timedelta(frame["step"].astype(float), unit="h"),
            "customer_id": frame["nameOrig"].astype(str),
            "payee_id": frame["nameDest"].astype(str),
            "payee_name": names,
            "amount_gbp": frame["amount"].astype(float),
            "cop_result": cop,
            "is_scam": is_scam,
            "typology": typology,
            "account_open_date": start - pd.Timedelta(days=400),
            "is_micro_business": 0,
            "is_known_biller": 0,
            "on_beneficiary_list": (is_scam == 0).astype(int),
            "beneficiary_names": beneficiaries,
            "balance_before_gbp": frame["oldbalanceOrg"].astype(float).clip(lower=0),
            "in_window": 1,
            "currency": "PAYSIM_UNITS",
        }
    )
    codes = [sort_code_and_account(payee) for payee in out["payee_id"].tolist()]
    out["payee_sort_code"] = [code for code, _ in codes]
    out["payee_account_number"] = [account for _, account in codes]
    out.attrs["amount_units_assumed_gbp"] = False
    out.attrs["label_source"] = "paysim_isFraud_plus_simulated_typology_and_cop"
    return out
