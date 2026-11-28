"""Train, evaluate, and write the artifacts the API and dashboard load.

The command writes metrics from this process. Nothing in the report is typed in
by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from appfraud.config import (
    COP_DISTRIBUTIONS,
    COST_HOLD_GBP,
    COST_WARN_GBP,
    DEFAULT_SCENARIO_QUOTAS,
    DEFAULT_SEED,
    FEATURE_COLUMNS,
    FPR_HOLD,
    FPR_WARN,
    HYPOTHETICAL_BASE_RATE,
    MODEL_VERSION,
    P_STOP_HOLD,
    P_STOP_WARN,
    PAYSIM_COLUMNS,
    REIMBURSEMENT_CAP_GBP,
    REIMBURSEMENT_RATE,
    SENDING_PSP_SHARE,
    artifact_dir,
)
from appfraud.data.features import engineer_features
from appfraud.data.generate import generate_dataset, scale_quotas
from appfraud.data.splits import fit_early_stop_split, time_split
from appfraud.model.evaluate import (
    average_precision,
    brier,
    classification_counts,
    decide,
    expected_cost,
    precision_at_k,
    precision_from_rates,
    roc_auc,
    sending_psp_loss,
    threshold_for_fpr,
)
from appfraud.model.explain import positive_class_shap
from appfraud.model.train import (
    PlattCalibrator,
    ablation_feature_columns,
    fit_isotonic,
    rules_raw_score,
    train_lightgbm,
    train_logistic,
    train_typology,
)
from appfraud.report import write_report
from appfraud.scoring import load_runtime, score_payment

LOG = logging.getLogger("appfraud.pipeline")

PART_COLUMNS = [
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
]

CAVEAT = (
    "These payments are simulated. PaySim's published fraud flag is not UK APP fraud, "
    "there is no public Faster Payments APP dataset, and Confirmation of Payee was drawn "
    "from a typology-conditional table rather than observed. Do not read the metrics as "
    "a production false-positive rate or as evidence the model would generalise to a bank book."
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _ranking(y_true: np.ndarray, scores: np.ndarray) -> dict:
    block: dict = {
        "pr_auc": average_precision(y_true, scores),
        "roc_auc": roc_auc(y_true, scores),
        "recall_at_fpr": {},
        "precision_at_k": {},
    }
    for target in (0.005, 0.01):
        block["recall_at_fpr"][str(target)] = threshold_for_fpr(y_true, scores, target)
    for k in (50, 100, 500):
        block["precision_at_k"][str(k)] = precision_at_k(y_true, scores, k)
    return block


def _reliability(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        if index < bins - 1:
            mask = (probs >= low) & (probs < high)
        else:
            mask = (probs >= low) & (probs <= high)
        if int(mask.sum()) == 0:
            continue
        rows.append(
            {
                "bin_low": low,
                "bin_high": high,
                "n": int(mask.sum()),
                "mean_predicted": float(probs[mask].mean()),
                "fraction_positive": float(y_true[mask].mean()),
            }
        )
    return rows


def _costmin_threshold(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 251)))
    allow = np.full(len(y_true), "allow", dtype=object)
    best_cost = float(expected_cost(y_true, amounts, allow).mean())
    best_threshold = float(np.max(scores) + 1.0)
    for threshold in candidates:
        decisions = np.where(scores >= threshold, "hold", "allow")
        cost = float(expected_cost(y_true, amounts, decisions).mean())
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_threshold = float(threshold)
    return best_threshold


def _parts(row: pd.Series) -> dict:
    parts: dict = {}
    for column in PART_COLUMNS:
        value = row[column]
        if column in {"customer_median_amount", "customer_amount_std"} and pd.isna(value):
            value = 0.0
        parts[column] = value
    return parts


def _write_samples(raw: pd.DataFrame, window: pd.DataFrame, seed: int, root: Path) -> None:
    sample_dir = root / "data" / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    scam = window[window["is_scam"] == 1]
    legit = window[window["is_scam"] == 0]
    taken = pd.concat(
        [
            scam.sample(n=min(80, len(scam)), random_state=seed) if len(scam) else scam,
            legit.sample(n=min(320, len(legit)), random_state=seed),
        ],
        ignore_index=True,
    ).sort_values(["timestamp", "seq"])
    fps_columns = [
        "txn_id",
        "timestamp",
        "customer_id",
        "payee_sort_code",
        "payee_account_number",
        "payee_name",
        "amount_gbp",
        "currency",
        "cop_result",
        "account_open_date",
        "balance_before_gbp",
        "is_micro_business",
        "is_known_biller",
        "on_beneficiary_list",
        "is_scam",
        "typology",
    ]
    taken.loc[:, fps_columns].to_csv(sample_dir / "fps_sample.csv", index=False)
    raw_by_id = raw.drop_duplicates("txn_id").set_index("txn_id")
    paysim = raw_by_id.loc[taken["txn_id"], PAYSIM_COLUMNS].reset_index()
    paysim.to_csv(sample_dir / "paysim_like_sample.csv", index=False)


def _plots(out_dir: Path, curves: dict, reliability: list[dict], shap_frame: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    for name, (y_true, scores) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        axis.plot(recall, precision, label=name, linewidth=2)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title("Test precision-recall")
    axis.legend(frameon=False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(figures / "pr_curve.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    if reliability:
        axis.plot(
            [row["mean_predicted"] for row in reliability],
            [row["fraction_positive"] for row in reliability],
            marker="o",
            linewidth=2,
            label="Platt, test window",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#888888", label="Perfect")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Fraction that were simulated scams")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title("Calibration on the test window")
    axis.legend(frameon=False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(figures / "calibration.png", dpi=140)
    plt.close(figure)

    top = shap_frame.head(15).iloc[::-1]
    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    axis.barh(top["feature"], top["mean_abs_shap"], color="#0B3A6A")
    axis.set_xlabel("Mean absolute SHAP")
    axis.set_title("What moves the score (test sample)")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(figures / "shap_summary.png", dpi=140)
    plt.close(figure)


def run_pipeline(
    *,
    out_dir: Path | None = None,
    n_customers: int = 4000,
    n_days: int = 90,
    seed: int = DEFAULT_SEED,
    fast: bool = False,
    write_samples: bool = True,
) -> dict:
    """Generate data, train, evaluate, and write artifacts. Returns the metrics dict."""
    out_dir = out_dir or artifact_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]

    LOG.info("generating %s customers over %s days (seed %s)", n_customers, n_days, seed)
    raw = generate_dataset(n_customers=n_customers, n_days=n_days, seed=seed)
    if write_samples and not fast:
        generated = root / "data" / "generated"
        generated.mkdir(parents=True, exist_ok=True)
        raw.to_csv(generated / "paysim_schema_full.csv", index=False)

    LOG.info("engineering features on %s rows", len(raw))
    featured = engineer_features(raw)
    window = featured[featured["in_window"] == 1].reset_index(drop=True)
    if write_samples and not fast:
        _write_samples(raw, window, seed, root)

    train, calibration, test = time_split(window)
    fit, early = fit_early_stop_split(train)
    slices = (
        ("train", train),
        ("calibration", calibration),
        ("test", test),
        ("fit", fit),
        ("early", early),
    )
    for name, frame in slices:
        if frame["is_scam"].nunique() < 2:
            raise RuntimeError(f"{name} slice does not contain both classes")

    LOG.info(
        "rows train=%s calibration=%s test=%s",
        len(train),
        len(calibration),
        len(test),
    )
    logistic = train_logistic(train)
    lightgbm_model, n_trees = train_lightgbm(fit, early, train, fast=fast)
    ablation_columns = ablation_feature_columns()
    ablation_model, _ = train_lightgbm(
        fit,
        early,
        train,
        fast=fast,
        feature_columns=ablation_columns,
    )
    min_support = 3 if fast else 8
    typology_bundle = train_typology(train, min_support=min_support)

    y_test = test["is_scam"].astype(int).to_numpy()
    y_cal = calibration["is_scam"].astype(int).to_numpy()
    amount_test = test["amount_gbp"].to_numpy(dtype=float)
    amount_cal = calibration["amount_gbp"].to_numpy(dtype=float)

    scores = {
        "rules": {
            "train": rules_raw_score(train),
            "calibration": rules_raw_score(calibration),
            "test": rules_raw_score(test),
        },
        "logistic": {
            "train": logistic.predict_proba(train.loc[:, FEATURE_COLUMNS].astype(float))[:, 1],
            "calibration": logistic.predict_proba(calibration.loc[:, FEATURE_COLUMNS].astype(float))[:, 1],
            "test": logistic.predict_proba(test.loc[:, FEATURE_COLUMNS].astype(float))[:, 1],
        },
        "lightgbm": {
            "train": lightgbm_model.predict_proba(train.loc[:, FEATURE_COLUMNS].astype(float))[:, 1],
            "calibration": lightgbm_model.predict_proba(
                calibration.loc[:, FEATURE_COLUMNS].astype(float)
            )[:, 1],
            "test": lightgbm_model.predict_proba(test.loc[:, FEATURE_COLUMNS].astype(float))[:, 1],
        },
    }
    calibrators = {
        name: PlattCalibrator().fit(scores[name]["calibration"], y_cal) for name in scores
    }
    calibrated_test = {
        name: np.clip(calibrators[name].predict(scores[name]["test"]), 0.0, 1.0) for name in scores
    }
    calibrated_cal = {
        name: np.clip(calibrators[name].predict(scores[name]["calibration"]), 0.0, 1.0)
        for name in scores
    }
    isotonic = fit_isotonic(scores["lightgbm"]["calibration"], y_cal)
    if isotonic is None:
        isotonic_test = np.full(len(y_test), float(y_cal.mean()))
    else:
        isotonic_test = np.clip(isotonic.predict(scores["lightgbm"]["test"]), 0.0, 1.0)

    ranking = {name: _ranking(y_test, scores[name]["test"]) for name in scores}
    for name in scores:
        ranking[name]["brier_calibrated"] = brier(y_test, calibrated_test[name])
    ranking["logistic"]["brier_raw"] = brier(y_test, np.clip(scores["logistic"]["test"], 0, 1))
    ranking["lightgbm"]["brier_raw"] = brier(y_test, np.clip(scores["lightgbm"]["test"], 0, 1))

    hold_spec = threshold_for_fpr(y_cal, calibrated_cal["lightgbm"], FPR_HOLD)
    warn_spec = threshold_for_fpr(y_cal, calibrated_cal["lightgbm"], FPR_WARN)
    t_hold = float(hold_spec["threshold"])
    t_warn = float(min(warn_spec["threshold"], t_hold))
    decisions = decide(calibrated_test["lightgbm"], t_warn, t_hold)
    intervene = np.where(decisions == "allow", "allow", "flag")

    hold_counts = classification_counts(y_test, decisions, "hold")
    flag_counts = classification_counts(y_test, intervene, "flag")
    cost_allow = expected_cost(y_test, amount_test, np.full(len(y_test), "allow", dtype=object))
    cost_policy = expected_cost(y_test, amount_test, decisions)
    costmin_threshold = _costmin_threshold(y_cal, calibrated_cal["lightgbm"], amount_cal)
    costmin_decisions = np.where(
        calibrated_test["lightgbm"] >= costmin_threshold, "hold", "allow"
    )
    cost_costmin = expected_cost(y_test, amount_test, costmin_decisions)
    costmin_counts = classification_counts(y_test, costmin_decisions, "hold")

    by_typology = {}
    for typology, _group in test[test["is_scam"] == 1].groupby("typology"):
        mask = (test["typology"].to_numpy() == typology) & (y_test == 1)
        n_typ = int(mask.sum())
        if n_typ == 0:
            continue
        by_typology[str(typology)] = {
            "n": n_typ,
            "hold_recall": float(((decisions == "hold") & mask).sum() / n_typ),
            "intervene_recall": float(((decisions != "allow") & mask).sum() / n_typ),
        }

    ablation_scores = ablation_model.predict_proba(test.loc[:, ablation_columns].astype(float))[:, 1]
    ablation_at_fpr = threshold_for_fpr(y_test, ablation_scores, FPR_HOLD)

    typology_metrics: dict = {"trained": typology_bundle is not None}
    if typology_bundle is not None:
        from sklearn.metrics import f1_score, precision_recall_fscore_support

        scaler, typology_model, _classes = typology_bundle
        test_scam = test[test["is_scam"] == 1]
        predicted = typology_model.predict(scaler.transform(test_scam.loc[:, FEATURE_COLUMNS].astype(float)))
        actual = test_scam["typology"].astype(str).to_numpy()
        labels = sorted(set(actual))
        macro = float(f1_score(actual, predicted, average="macro", labels=labels, zero_division=0))
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=labels, zero_division=0
        )
        typology_metrics.update(
            {
                "macro_f1": macro,
                "per_class": {
                    label: {
                        "precision": float(precision[i]),
                        "recall": float(recall[i]),
                        "f1": float(f1[i]),
                        "support": int(support[i]),
                    }
                    for i, label in enumerate(labels)
                },
            }
        )

    LOG.info("computing SHAP on a test sample")
    import shap

    sample_n = min(400 if fast else 2000, len(test))
    sample = test.sample(n=sample_n, random_state=seed)
    sample_x = sample.loc[:, FEATURE_COLUMNS].astype(float)
    explainer = shap.TreeExplainer(lightgbm_model)
    shap_values = positive_class_shap(explainer.shap_values(sample_x))
    mean_abs = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap.summary_plot(shap_values, sample_x, show=False, max_display=15)
        plt.tight_layout()
        (out_dir / "figures").mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / "figures" / "shap_beeswarm.png", dpi=140, bbox_inches="tight")
        plt.close()
    except Exception:
        LOG.warning("SHAP beeswarm plot was not written", exc_info=True)

    victim_customers = window.loc[window["is_scam"] == 1, "customer_id"].nunique()
    customers_in_window = window["customer_id"].nunique()
    quotas = scale_quotas(
        n_customers,
        DEFAULT_SCENARIO_QUOTAS,
        n_micro=int(round(n_customers * 0.08)),
    )
    metrics = {
        "model_version": f"{MODEL_VERSION}+seed{seed}",
        "seed": seed,
        "data": {
            "source": "synthetic_paysim_schema",
            "seed": seed,
            "n_customers": n_customers,
            "n_days": n_days,
            "window_start": str(window["timestamp"].min()),
            "window_end": str(window["timestamp"].max()),
            "n_rows_including_history": int(len(featured)),
            "n_rows_window": int(len(window)),
            "n_scam": int(window["is_scam"].sum()),
            "scam_rate": float(window["is_scam"].mean()),
            "victim_rate_customers": float(victim_customers / max(1, customers_in_window)),
            "typology_counts": {
                str(key): int(value)
                for key, value in window.loc[window["is_scam"] == 1, "typology"].value_counts().items()
            },
            "scenario_quotas": quotas,
            "cop_distributions": {
                key: [{"result": label, "probability": weight} for label, weight in pairs]
                for key, pairs in COP_DISTRIBUTIONS.items()
            },
            "caveat": CAVEAT,
        },
        "split": {
            "train": int(len(train)),
            "fit": int(len(fit)),
            "early_stop": int(len(early)),
            "calibration": int(len(calibration)),
            "test": int(len(test)),
            "train_end": str(train["timestamp"].max()),
            "calibration_start": str(calibration["timestamp"].min()),
            "calibration_end": str(calibration["timestamp"].max()),
            "test_start": str(test["timestamp"].min()),
            "test_end": str(test["timestamp"].max()),
            "test_scams": int(y_test.sum()),
            "test_scam_rate": float(y_test.mean()),
        },
        "lightgbm_trees": n_trees,
        "models": ranking,
        "calibration": {
            "method_deployed": "platt",
            "lightgbm_brier_raw": ranking["lightgbm"]["brier_raw"],
            "lightgbm_brier_platt": ranking["lightgbm"]["brier_calibrated"],
            "lightgbm_brier_isotonic": brier(y_test, isotonic_test),
            "reliability_deciles": _reliability(y_test, calibrated_test["lightgbm"]),
        },
        "operating_point": {
            "thresholds_on": "platt_calibrated_probability",
            "t_warn": t_warn,
            "t_hold": t_hold,
            "calibration_hold": hold_spec,
            "calibration_warn": warn_spec,
            "cost_assumptions": {
                "reimbursement_rate": REIMBURSEMENT_RATE,
                "sending_share": SENDING_PSP_SHARE,
                "cap_gbp": REIMBURSEMENT_CAP_GBP,
                "cost_hold_gbp": COST_HOLD_GBP,
                "cost_warn_gbp": COST_WARN_GBP,
                "p_stop_hold": P_STOP_HOLD,
                "p_stop_warn": P_STOP_WARN,
                "fpr_hold": FPR_HOLD,
                "fpr_warn": FPR_WARN,
            },
            "test": {
                "n": int(len(test)),
                "holds": int((decisions == "hold").sum()),
                "warns": int((decisions == "warn").sum()),
                "allows": int((decisions == "allow").sum()),
                "hold_precision": hold_counts["precision"],
                "hold_recall": hold_counts["recall"],
                "hold_fpr": hold_counts["fpr"],
                "warn_or_hold_precision": flag_counts["precision"],
                "warn_or_hold_recall": flag_counts["recall"],
                "warn_or_hold_fpr": flag_counts["fpr"],
                "cost_per_payment_allow_all": float(cost_allow.mean()),
                "cost_per_payment_policy": float(cost_policy.mean()),
                "cost_per_payment_costmin_hold": float(cost_costmin.mean()),
                "total_cost_allow_all": float(cost_allow.sum()),
                "total_cost_policy": float(cost_policy.sum()),
                "total_cost_costmin_hold": float(cost_costmin.sum()),
                "costmin_threshold": costmin_threshold,
                "costmin_precision": costmin_counts["precision"],
                "costmin_recall": costmin_counts["recall"],
                "costmin_fpr": costmin_counts["fpr"],
                "costmin_holds": costmin_counts["flagged"],
                "by_typology": by_typology,
                "hypothetical_precision": {
                    "base_rate": HYPOTHETICAL_BASE_RATE,
                    "precision": precision_from_rates(
                        hold_counts["recall"], hold_counts["fpr"], HYPOTHETICAL_BASE_RATE
                    ),
                    "note": (
                        "Illustrative arithmetic only. 0.05% is not a measured Faster "
                        "Payments APP base rate. It shows how precision moves if recall "
                        "and the false-positive rate stayed the same at a much rarer base rate."
                    ),
                },
                "mean_loss_if_scam_completes": float(sending_psp_loss(amount_test[y_test == 1]).mean())
                if y_test.sum()
                else None,
            },
        },
        "ablation_no_cop": {
            "pr_auc": average_precision(y_test, ablation_scores),
            "recall_at_fpr_0.005": ablation_at_fpr["recall"],
            "fpr": ablation_at_fpr["fpr"],
        },
        "typology_model": typology_metrics,
        "shap_mean_abs": mean_abs.to_dict(orient="records"),
        "shap_sample_rows": int(sample_n),
    }
    metrics = _jsonable(metrics)

    bundle = {
        "model": lightgbm_model,
        "calibrator": calibrators["lightgbm"],
        "typology_model": None if typology_bundle is None else typology_bundle[1],
        "typology_scaler": None if typology_bundle is None else typology_bundle[0],
        "feature_columns": FEATURE_COLUMNS,
        "t_warn": t_warn,
        "t_hold": t_hold,
        "model_version": metrics["model_version"],
    }
    joblib.dump(bundle, out_dir / "runtime.joblib")
    joblib.dump(
        {
            "logistic": logistic,
            "rules_calibrator": calibrators["rules"],
            "logistic_calibrator": calibrators["logistic"],
        },
        out_dir / "baselines.joblib",
    )

    predictions = pd.DataFrame(
        {
            "txn_id": test["txn_id"].to_numpy(),
            "is_scam": y_test,
            "typology": test["typology"].astype(str).to_numpy(),
            "amount_gbp": amount_test,
            "score_raw_rules": scores["rules"]["test"],
            "score_raw_logistic": scores["logistic"]["test"],
            "score_raw_lightgbm": scores["lightgbm"]["test"],
            "score_calibrated": calibrated_test["lightgbm"],
            "decision": decisions,
        }
    )
    predictions.to_csv(out_dir / "test_predictions.csv", index=False)

    runtime = load_runtime(out_dir)
    examples: list[dict] = []
    test_view = test.reset_index(drop=True).copy()
    test_view["decision"] = decisions
    test_view["score_calibrated"] = calibrated_test["lightgbm"]
    test_view["score_raw_lightgbm"] = scores["lightgbm"]["test"]
    chosen_allow = test_view[test_view["decision"] == "allow"].sample(
        n=min(40, int((test_view["decision"] == "allow").sum())),
        random_state=seed,
    )
    chosen_flagged = test_view[test_view["decision"] != "allow"]
    queue = pd.concat([chosen_flagged, chosen_allow], ignore_index=True)
    queue_columns = [
        "txn_id",
        "payee_sort_code",
        "payee_account_number",
        "payee_name",
        "is_scam",
        "typology",
        "decision",
        "score_calibrated",
        *PART_COLUMNS,
    ]
    queue.loc[:, queue_columns].to_csv(out_dir / "test_queue.csv", index=False)

    example_pool = []
    for typology in ("impersonation_police_bank", "invoice_mandate", "purchase"):
        hit = test_view[(test_view["decision"] == "hold") & (test_view["typology"] == typology)]
        if len(hit):
            example_pool.append(hit.sort_values("score_calibrated", ascending=False).iloc[0])
    false_positive = test_view[(test_view["decision"] == "hold") & (test_view["is_scam"] == 0)]
    if len(false_positive):
        example_pool.append(false_positive.sort_values("score_calibrated", ascending=False).iloc[0])
    if not example_pool:
        example_pool.append(test_view.sort_values("score_calibrated", ascending=False).iloc[0])

    for row in example_pool:
        result = score_payment(runtime, _parts(row))
        if abs(result.risk_score - float(row["score_calibrated"])) > 1e-4:
            raise RuntimeError("rescore does not match the batch score")
        examples.append(
            {
                "txn_id": str(row["txn_id"]),
                "decision": result.decision,
                "typology": str(row["typology"]),
                "is_scam": int(row["is_scam"]),
                "amount_gbp": float(row["amount_gbp"]),
                "risk_score": result.risk_score,
                "warning_text": result.warning_text,
                "reasons": [
                    reason["text"]
                    for reason in result.reasons
                    if reason["direction"] == "increases_risk"
                ][:3],
            }
        )
    metrics["examples"] = examples

    _plots(
        out_dir,
        {name: (y_test, scores[name]["test"]) for name in ("rules", "logistic", "lightgbm")},
        metrics["calibration"]["reliability_deciles"],
        mean_abs,
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if not fast:
        write_report(metrics, root / "reports" / "model_report.md")
    LOG.info(
        "test PR-AUC rules=%.3f logistic=%.3f lightgbm=%.3f",
        ranking["rules"]["pr_auc"],
        ranking["logistic"]["pr_auc"],
        ranking["lightgbm"]["pr_auc"],
    )
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train the APP scam scorer and write artifacts.")
    parser.add_argument("--customers", type=int, default=4000)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    run_pipeline(
        out_dir=Path(args.out) if args.out else None,
        n_customers=args.customers,
        n_days=args.days,
        seed=args.seed,
        fast=args.fast,
        write_samples=not args.fast,
    )


if __name__ == "__main__":
    main()
