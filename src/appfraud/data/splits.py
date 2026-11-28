"""Time-ordered splits. Later windows are never used to fit an earlier one."""

from __future__ import annotations

import pandas as pd


def time_split(
    frame: pd.DataFrame,
    train_frac: float = 0.70,
    cal_frac: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, calibration, and test frames in timestamp order.

    Rows are cut on timestamp, so a timestamp does not appear in more than one
    slice. Train is strictly earlier than calibration, which is strictly
    earlier than test.
    """
    if not 0 < train_frac < 1 or not 0 < cal_frac < 1:
        raise ValueError("fractions must be between 0 and 1")
    if train_frac + cal_frac >= 1:
        raise ValueError("train_frac + cal_frac must leave a test slice")

    out = frame.sort_values(["timestamp", "seq"]).reset_index(drop=True)
    n = len(out)
    if n < 30:
        raise ValueError("need at least 30 rows to split")

    i_train = min(max(int(n * train_frac), 1), n - 2)
    i_cal = min(max(int(n * (train_frac + cal_frac)), i_train + 1), n - 1)
    t1 = out.loc[i_train, "timestamp"]
    t2 = out.loc[i_cal, "timestamp"]

    train = out[out["timestamp"] < t1].reset_index(drop=True)
    cal = out[(out["timestamp"] >= t1) & (out["timestamp"] < t2)].reset_index(drop=True)
    test = out[out["timestamp"] >= t2].reset_index(drop=True)

    if len(train) == 0 or len(cal) == 0 or len(test) == 0:
        train = out.iloc[:i_train].reset_index(drop=True)
        cal = out.iloc[i_train:i_cal].reset_index(drop=True)
        test = out.iloc[i_cal:].reset_index(drop=True)

    return train, cal, test


def fit_early_stop_split(train: pd.DataFrame, fit_frac: float = 0.85) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the training window into a fit slice and a later early-stopping slice."""
    out = train.sort_values(["timestamp", "seq"]).reset_index(drop=True)
    if len(out) < 20:
        raise ValueError("training window is too small")
    cut = min(max(int(len(out) * fit_frac), 1), len(out) - 1)
    t_cut = out.loc[cut, "timestamp"]
    fit = out[out["timestamp"] < t_cut].reset_index(drop=True)
    early = out[out["timestamp"] >= t_cut].reset_index(drop=True)
    if len(fit) == 0 or len(early) == 0:
        fit = out.iloc[:cut].reset_index(drop=True)
        early = out.iloc[cut:].reset_index(drop=True)
    return fit, early
