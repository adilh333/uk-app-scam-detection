import pandas as pd

from appfraud.config import FEATURE_COLUMNS
from appfraud.data.features import engineer_features


def _row(**overrides) -> dict:
    row = {
        "seq": 1,
        "txn_id": "T00000001",
        "timestamp": pd.Timestamp("2025-02-01 10:00:00"),
        "customer_id": "C1",
        "payee_id": "P1",
        "payee_name": "Harbour Water",
        "amount_gbp": 10.0,
        "cop_result": "match",
        "account_open_date": pd.Timestamp("2020-01-01"),
        "is_micro_business": 0,
        "is_known_biller": 1,
        "on_beneficiary_list": 1,
        "beneficiary_names": "Harbour Water|Owen Smith",
        "balance_before_gbp": 1000.0,
        "is_scam": 0,
        "typology": "none",
        "in_window": 1,
    }
    row.update(overrides)
    return row


def test_history_uses_only_earlier_payments():
    frame = pd.DataFrame(
        [
            _row(seq=1, txn_id="T1", timestamp=pd.Timestamp("2025-02-01 10:00:00"), amount_gbp=10),
            _row(seq=2, txn_id="T2", timestamp=pd.Timestamp("2025-02-03 10:00:00"), amount_gbp=20),
            _row(seq=3, txn_id="T3", timestamp=pd.Timestamp("2025-02-05 10:00:00"), amount_gbp=30),
            _row(
                seq=4,
                txn_id="T4",
                timestamp=pd.Timestamp("2025-02-07 10:00:00"),
                amount_gbp=80,
                payee_id="P2",
                payee_name="Owen Smyth",
                on_beneficiary_list=0,
                is_known_biller=0,
            ),
            _row(
                seq=5,
                txn_id="T5",
                timestamp=pd.Timestamp("2025-02-08 10:00:00"),
                amount_gbp=15,
                customer_id="C2",
                payee_id="P2",
                payee_name="Owen Smyth",
                on_beneficiary_list=0,
                is_known_biller=0,
                beneficiary_names="Harbour Water",
            ),
            _row(seq=6, txn_id="T6", timestamp=pd.Timestamp("2025-02-09 12:00:00"), amount_gbp=5000),
        ]
    )
    features = engineer_features(frame).set_index("txn_id")
    first = features.loc["T1"]
    fourth = features.loc["T4"]
    fifth = features.loc["T5"]
    sixth = features.loc["T6"]

    assert first["customer_prior_txn_count"] == 0
    assert first["thin_history"] == 1
    assert first["amount_to_median_ratio"] == 1
    assert first["is_new_payee"] == 0
    assert first["max_name_similarity"] == 1

    assert fourth["customer_prior_txn_count"] == 3
    assert fourth["amount_to_median_ratio"] == 4
    assert fourth["is_new_payee"] == 1
    assert fourth["prior_payments_to_payee"] == 0
    assert fourth["payee_prior_payers"] == 0
    assert fourth["days_since_prev_txn"] == 2
    assert fourth["txn_count_24h"] == 0

    assert fifth["payee_prior_payers"] == 1
    # A later £5,000 payment must not change the earlier ratio.
    assert fourth["amount_to_median_ratio"] == 4
    assert sixth["customer_prior_txn_count"] == 4
    assert "is_scam" not in FEATURE_COLUMNS
    assert "typology" not in FEATURE_COLUMNS
