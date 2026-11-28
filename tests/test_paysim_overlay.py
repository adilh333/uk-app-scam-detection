import pandas as pd

from appfraud.config import PAYSIM_COLUMNS
from appfraud.data.accounts import SORT_CODE_RE
from appfraud.data.features import engineer_features
from appfraud.data.paysim import overlay_paysim_as_fps


def test_overlay_labels_only_fraud_rows_and_can_be_featurised():
    rows = []
    for step, is_fraud, amount in (
        (1, 0, 50),
        (2, 0, 80),
        (3, 1, 4000),
        (4, 0, 25),
        (5, 1, 900),
    ):
        rows.append(
            {
                "step": step,
                "type": "TRANSFER" if amount >= 1000 else "PAYMENT",
                "amount": amount,
                "nameOrig": "C0000000001",
                "nameDest": f"C0000000{step:03d}",
                "oldbalanceOrg": 5000,
                "newbalanceOrig": 5000 - amount,
                "oldbalanceDest": 10,
                "newbalanceDest": 10 + amount,
                "isFraud": is_fraud,
                "isFlaggedFraud": 0,
            }
        )
    paysim = pd.DataFrame(rows)
    assert list(paysim.columns) == PAYSIM_COLUMNS
    fps = overlay_paysim_as_fps(paysim, seed=3)
    assert fps.attrs["amount_units_assumed_gbp"] is False
    assert fps.loc[fps["is_scam"] == 0, "typology"].eq("none").all()
    assert fps.loc[fps["is_scam"] == 1, "typology"].ne("none").all()
    assert fps["payee_sort_code"].map(lambda value: bool(SORT_CODE_RE.match(value))).all()
    featured = engineer_features(fps)
    assert len(featured) == len(fps)
    assert featured["log_amount"].notna().all()
