"""Reviewer dashboard for the simulated Faster Payments APP scorer.

Run from the repo root with:

    PYTHONPATH=src streamlit run src/appfraud/dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from appfraud.config import artifact_dir
from appfraud.scoring import load_runtime, score_payment

st.set_page_config(
    page_title="APP scam check",
    page_icon="£",
    layout="wide",
)

ARTIFACTS = artifact_dir()


def _parts_from_row(row: pd.Series) -> dict:
    parts = {
        "amount_gbp": float(row["amount_gbp"]),
        "timestamp": pd.Timestamp(row["timestamp"]),
        "account_open_date": pd.Timestamp(row["account_open_date"]),
        "cop_result": str(row["cop_result"]),
        "is_new_payee": int(row["is_new_payee"]),
        "on_beneficiary_list": int(row["on_beneficiary_list"]),
        "prior_payments_to_payee": int(row["prior_payments_to_payee"]),
        "customer_median_amount": float(row["customer_median_amount"])
        if pd.notna(row["customer_median_amount"])
        else 0.0,
        "customer_amount_std": float(row["customer_amount_std"])
        if pd.notna(row["customer_amount_std"])
        else 0.0,
        "customer_prior_txn_count": int(row["customer_prior_txn_count"]),
        "txn_count_1h": int(row["txn_count_1h"]),
        "txn_count_24h": int(row["txn_count_24h"]),
        "txn_count_7d": int(row["txn_count_7d"]),
        "amount_sum_24h": float(row["amount_sum_24h"]),
        "days_since_prev_txn": float(row["days_since_prev_txn"]),
        "payee_prior_payers": int(row["payee_prior_payers"]),
        "max_name_similarity": float(row["max_name_similarity"]),
        "is_micro_business": int(row["is_micro_business"]),
        "is_known_biller": int(row["is_known_biller"]),
        "balance_before_gbp": float(row["balance_before_gbp"]),
    }
    return parts


BILL = {
    "label": "Saved energy bill",
    "note": "A payment to a known biller, in line with the customer's usual amount.",
    "payee_name": "Harbour Water",
    "payee_sort_code": "04-12-88",
    "payee_account_number": "10293847",
    "parts": {
        "amount_gbp": 86.0,
        "timestamp": pd.Timestamp("2025-03-04 11:20:00"),
        "account_open_date": pd.Timestamp("2021-06-01"),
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
    },
}


@st.cache_resource
def get_runtime():
    return load_runtime(ARTIFACTS)


@st.cache_data
def get_metrics() -> dict:
    path = ARTIFACTS / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def get_queue() -> pd.DataFrame:
    frame = pd.read_csv(ARTIFACTS / "test_queue.csv")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["account_open_date"] = pd.to_datetime(frame["account_open_date"])
    return frame


def _decision_badge(decision: str, score: float) -> None:
    label = f"{decision.upper()}  ·  {score:.1%} probability"
    if decision == "allow":
        st.success(label)
    elif decision == "warn":
        st.warning(label)
    else:
        st.error(label)


def page_score() -> None:
    runtime = get_runtime()
    queue = get_queue()
    holds = queue[(queue["decision"] == "hold") & (queue["is_scam"] == 1)]
    allows = queue[(queue["decision"] == "allow") & (queue["is_scam"] == 0)]
    options: dict[str, dict] = {"Saved energy bill": BILL}
    if len(holds):
        row = holds.sort_values("score_calibrated", ascending=False).iloc[0]
        options["Backtest hold (simulated scam)"] = {
            "label": f"Backtest {row['txn_id']}",
            "note": (
                f"A test-window payment the deployed policy held. "
                f"Simulated typology: {row['typology']}. "
                "The label exists only because this is a backtest."
            ),
            "payee_name": str(row["payee_name"]),
            "payee_sort_code": str(row["payee_sort_code"]),
            "payee_account_number": str(row["payee_account_number"]),
            "parts": _parts_from_row(row),
            "meta": row,
        }
    if len(allows):
        row = allows.sort_values("score_calibrated").iloc[0]
        options["Backtest allow (simulated legitimate)"] = {
            "label": f"Backtest {row['txn_id']}",
            "note": "A test-window payment the deployed policy allowed. Simulated label: legitimate.",
            "payee_name": str(row["payee_name"]),
            "payee_sort_code": str(row["payee_sort_code"]),
            "payee_account_number": str(row["payee_account_number"]),
            "parts": _parts_from_row(row),
            "meta": row,
        }

    choice = st.selectbox("Payment", list(options))
    example = options[choice]
    parts = example["parts"]
    result = score_payment(runtime, parts)

    left, right = st.columns([1, 1])
    with left:
        st.caption(example["note"])
        st.markdown(
            f"**£{parts['amount_gbp']:,.2f}** to {example['payee_name']}  \n"
            f"`{example['payee_sort_code']}` / `{example['payee_account_number']}`"
        )
        detail = {
            "Confirmation of Payee": str(parts["cop_result"]).replace("_", " "),
            "New payee": "yes" if parts["is_new_payee"] else "no",
            "Known biller": "yes" if parts["is_known_biller"] else "no",
            "Prior payments to this payee": int(parts["prior_payments_to_payee"]),
            "Typical payment": f"£{parts['customer_median_amount']:,.0f}",
            "Payments in the last 24 hours": int(parts["txn_count_24h"]),
            "Balance before": f"£{parts['balance_before_gbp']:,.0f}",
            "When": str(pd.Timestamp(parts["timestamp"])),
        }
        st.dataframe(
            pd.DataFrame({"Field": list(detail), "Value": list(detail.values())}),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        _decision_badge(result.decision, result.risk_score)
        st.caption(
            f"Warn at or above {result.threshold_warn:.1%}. "
            f"Hold at or above {result.threshold_hold:.1%}. "
            f"Model {result.model_version}."
        )
        st.markdown("**Why the score moved**")
        for reason in result.reasons:
            arrow = "▲" if reason["direction"] == "increases_risk" else "▼"
            st.write(f"{arrow} {reason['text']}")
        if result.warning_text:
            st.markdown("**Customer warning**")
            st.info(result.warning_text)
            if result.suggested_typology:
                st.caption(
                    f"Typology hint: {result.suggested_typology.replace('_', ' ')} "
                    f"({result.typology_confidence:.0%} confidence). "
                    "A hint for the wording, not a finding."
                )
        meta = example.get("meta")
        if meta is not None:
            label = "simulated scam" if int(meta["is_scam"]) == 1 else "simulated legitimate"
            st.caption(f"Backtest label: {label}. Not shown to the customer.")


def page_queue() -> None:
    queue = get_queue()
    decision = st.radio("Show", ["hold", "warn", "allow", "all"], horizontal=True)
    view = queue if decision == "all" else queue[queue["decision"] == decision]
    st.caption(
        f"{len(view):,} payments in this view. "
        "Labels are simulated ground truth from the backtest, for reviewers only."
    )
    show = view[
        [
            "txn_id",
            "timestamp",
            "amount_gbp",
            "decision",
            "score_calibrated",
            "cop_result",
            "is_new_payee",
            "typology",
            "is_scam",
            "payee_sort_code",
            "payee_account_number",
        ]
    ].copy()
    show["score_calibrated"] = show["score_calibrated"].map(lambda value: f"{value:.1%}")
    show["amount_gbp"] = show["amount_gbp"].map(lambda value: f"£{value:,.2f}")
    st.dataframe(show, hide_index=True, use_container_width=True, height=420)


def page_metrics() -> None:
    metrics = get_metrics()
    models = metrics["models"]
    operating = metrics["operating_point"]["test"]
    cards = st.columns(4)
    cards[0].metric("LightGBM PR-AUC", f"{models['lightgbm']['pr_auc']:.3f}")
    cards[1].metric("Logistic PR-AUC", f"{models['logistic']['pr_auc']:.3f}")
    cards[2].metric("Rules PR-AUC", f"{models['rules']['pr_auc']:.3f}")
    cards[3].metric("Hold recall", f"{operating['hold_recall']:.1%}")

    rows = []
    for name in ("rules", "logistic", "lightgbm"):
        block = models[name]
        rows.append(
            {
                "Model": name,
                "PR-AUC": block["pr_auc"],
                "ROC-AUC": block["roc_auc"],
                "Recall @ 0.5% FPR": block["recall_at_fpr"]["0.005"]["recall"],
                "Recall @ 1% FPR": block["recall_at_fpr"]["0.01"]["recall"],
                "Precision@100": block["precision_at_k"]["100"],
                "Precision@500": block["precision_at_k"]["500"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "Test window only. Thresholds were chosen on the earlier calibration window. "
        f"Hold precision {operating['hold_precision']:.1%}, "
        f"hold FPR {operating['hold_fpr']:.2%}, "
        f"warn-or-hold recall {operating['warn_or_hold_recall']:.1%}."
    )

    left, right = st.columns(2)
    pr_path = ARTIFACTS / "figures" / "pr_curve.png"
    cal_path = ARTIFACTS / "figures" / "calibration.png"
    if pr_path.exists():
        left.image(str(pr_path), caption="Precision-recall on the test window")
    if cal_path.exists():
        right.image(str(cal_path), caption="Platt calibration on the test window")

    st.markdown("**Hold recall by simulated typology**")
    typology_rows = [
        {"Typology": name, "Hold recall": row["hold_recall"], "Test scams": row["n"]}
        for name, row in operating["by_typology"].items()
    ]
    st.dataframe(pd.DataFrame(typology_rows), hide_index=True, use_container_width=True)
    st.caption(metrics["data"]["caveat"])


def page_shap() -> None:
    metrics = get_metrics()
    shap_path = ARTIFACTS / "figures" / "shap_summary.png"
    beeswarm = ARTIFACTS / "figures" / "shap_beeswarm.png"
    left, right = st.columns(2)
    if shap_path.exists():
        left.image(str(shap_path), caption="Mean absolute SHAP on a test sample")
    if beeswarm.exists():
        right.image(str(beeswarm), caption="SHAP values across the same sample")
    st.dataframe(pd.DataFrame(metrics["shap_mean_abs"]), hide_index=True, use_container_width=True)
    st.caption(
        "Positive SHAP pushes the scam score up. "
        "Confirmation of Payee features are simulated, so part of their importance is by construction. "
        f"Without those features, test PR-AUC is {metrics['ablation_no_cop']['pr_auc']:.3f}."
    )


def main() -> None:
    st.title("Faster Payments APP scam check")
    st.caption(
        "Explainable scoring for authorised push payments. "
        "Trained on simulated data because no public UK bank APP dataset exists. "
        "Not a live control, and not a reason to refuse a reimbursement."
    )
    if not (ARTIFACTS / "runtime.joblib").exists():
        st.error("No trained model in artifacts/. Run `python -m appfraud.pipeline` first.")
        return
    page = st.sidebar.radio(
        "View",
        ["Score a payment", "Flagged queue", "Model performance", "Why the score moved"],
    )
    st.sidebar.caption("Adil Hussain · portfolio model · simulated Faster Payments")
    if page == "Score a payment":
        page_score()
    elif page == "Flagged queue":
        page_queue()
    elif page == "Model performance":
        page_metrics()
    else:
        page_shap()


main()
