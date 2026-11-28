import pandas as pd

from appfraud.config import COP_RESULTS, PAYSIM_COLUMNS, TYPICAL_TYPOLOGIES
from appfraud.data.accounts import ACCOUNT_RE, SORT_CODE_RE
from appfraud.data.features import engineer_features
from appfraud.data.generate import generate_dataset, mutate_name
from appfraud.data.splits import time_split


def test_generator_is_deterministic_and_labelled():
    kwargs = {"n_customers": 40, "n_days": 21, "seed": 7}
    first = generate_dataset(**kwargs)
    second = generate_dataset(**kwargs)
    pd.testing.assert_frame_equal(first, second)

    assert set(PAYSIM_COLUMNS) <= set(first.columns)
    assert first["currency"].eq("GBP").all()
    assert first["isFraud"].eq(first["is_scam"]).all()
    assert first["isFlaggedFraud"].eq(0).all()
    assert first.loc[first["is_scam"] == 0, "typology"].eq("none").all()
    scam = first[first["is_scam"] == 1]
    assert scam["typology"].isin(TYPICAL_TYPOLOGIES).all()
    assert first["cop_result"].isin(COP_RESULTS).all()
    assert first["payee_sort_code"].map(lambda value: bool(SORT_CODE_RE.match(value))).all()
    assert first["payee_account_number"].map(lambda value: bool(ACCOUNT_RE.match(value))).all()
    if (scam["typology"] == "ceo").any():
        assert scam.loc[scam["typology"] == "ceo", "is_micro_business"].eq(1).all()

    featured = engineer_features(first)
    window = featured[featured["in_window"] == 1]
    invoice = window[window["typology"] == "invoice_mandate"]
    purchase = window[window["typology"] == "purchase"]
    if len(invoice) and len(purchase):
        assert invoice["max_name_similarity"].median() > purchase["max_name_similarity"].median()

    train, _calibration, test = time_split(window)
    assert train["timestamp"].max() < test["timestamp"].min()


def test_name_edit_stays_close():
    import numpy as np

    rng = np.random.default_rng(1)
    original = "Northwind Energy"
    edited = mutate_name(original, rng)
    assert edited != original
    assert edited[:4] == original[:4] or edited[-4:] == original[-4:] or len(edited) >= len(original) - 1
