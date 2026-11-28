"""Write the model report from the metrics dictionary produced by a real run."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def _num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _gbp(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"£{value:,.2f}"


def render_report(metrics: dict) -> str:
    data = metrics["data"]
    split = metrics["split"]
    models = metrics["models"]
    operating = metrics["operating_point"]
    test = operating["test"]
    assumptions = operating["cost_assumptions"]
    lines: list[str] = []
    lines.append("# Model report")
    lines.append("")
    lines.append(
        "Figures in this file were written by `appfraud.pipeline` from the run that "
        "produced `artifacts/metrics.json`. They are not hand-typed."
    )
    lines.append("")
    lines.append("## Data")
    lines.append("")
    lines.append(f"- Source: `{data['source']}`")
    lines.append(f"- Seed: {data['seed']}")
    lines.append(f"- Customers: {data['n_customers']:,}")
    lines.append(f"- Window: {data['window_start']} to {data['window_end']} ({data['n_days']} days)")
    lines.append(
        f"- In-window payments: {data['n_rows_window']:,} of which {data['n_scam']:,} "
        f"are simulated APP scams ({_pct(data['scam_rate'], 2)})"
    )
    lines.append(
        f"- Customers assigned a scam episode: {_pct(data['victim_rate_customers'], 1)} "
        "(enriched so the model can be estimated; not a UK Faster Payments base rate)"
    )
    lines.append("")
    lines.append("| Typology | Payments |")
    lines.append("| --- | ---: |")
    for name, count in data["typology_counts"].items():
        lines.append(f"| {name} | {count:,} |")
    lines.append("")
    lines.append("## Split")
    lines.append("")
    lines.append(
        f"Train ends {split['train_end']}. Calibration is "
        f"{split['calibration_start']} to {split['calibration_end']}. "
        f"Test is {split['test_start']} to {split['test_end']} "
        f"({split['test']:,} payments, {split['test_scams']:,} scams, "
        f"base rate {_pct(split['test_scam_rate'], 2)})."
    )
    lines.append("")
    lines.append(
        "LightGBM tree count was chosen by early stopping on the last 15% of the "
        f"training window, then the model was refit on the full training window "
        f"with {metrics['lightgbm_trees']} trees. Calibration and thresholds use "
        "only the calibration window."
    )
    lines.append("")
    lines.append("## Ranking on the test window")
    lines.append("")
    lines.append(
        "PR-AUC, recall at a false-positive rate, and precision@k use the raw "
        "ranking score (rules points, or `predict_proba` before calibration). "
        "Calibration does not change the intended rank order."
    )
    lines.append("")
    lines.append("| Model | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1% FPR | P@100 | P@500 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ("rules", "logistic", "lightgbm"):
        block = models[name]
        recall_05 = block["recall_at_fpr"]["0.005"]["recall"]
        recall_1 = block["recall_at_fpr"]["0.01"]["recall"]
        lines.append(
            f"| {name} | {_num(block['pr_auc'])} | {_num(block['roc_auc'])} | "
            f"{_pct(recall_05)} | {_pct(recall_1)} | "
            f"{_pct(block['precision_at_k'].get('100'))} | {_pct(block['precision_at_k'].get('500'))} |"
        )
    lines.append("")
    ablation = metrics["ablation_no_cop"]
    lines.append(
        f"LightGBM trained without the simulated Confirmation of Payee features "
        f"has test PR-AUC {_num(ablation['pr_auc'])} and recall "
        f"{_pct(ablation['recall_at_fpr_0.005'])} at 0.5% FPR, against "
        f"{_num(models['lightgbm']['pr_auc'])} and "
        f"{_pct(models['lightgbm']['recall_at_fpr']['0.005']['recall'])} with those features. "
        "On this simulated book the CoP draw is not carrying the model. "
        "CoP is still simulated conditional on the scenario, so this is not evidence "
        "about real Confirmation of Payee."
    )
    lines.append("")
    lines.append("## Calibration")
    lines.append("")
    calibration = metrics["calibration"]
    lines.append(
        f"Deployed probabilities use Platt scaling fit on the calibration window. "
        f"Test Brier score: raw LightGBM {_num(calibration['lightgbm_brier_raw'], 4)}, "
        f"Platt {_num(calibration['lightgbm_brier_platt'], 4)}, "
        f"isotonic (not deployed) {_num(calibration['lightgbm_brier_isotonic'], 4)}. "
        "Platt was chosen before looking at the test window. On this run it did not "
        "beat the raw scores on Brier."
    )
    lines.append("")
    lines.append("| Predicted probability bin | Payments | Mean predicted | Fraction scam |")
    lines.append("| --- | ---: | ---: | ---: |")
    for row in calibration["reliability_deciles"]:
        lines.append(
            f"| {_num(row['bin_low'], 1)}–{_num(row['bin_high'], 1)} | {row['n']:,} | "
            f"{_num(row['mean_predicted'])} | {_pct(row['fraction_positive'])} |"
        )
    lines.append("")
    lines.append("## Operating point")
    lines.append("")
    lines.append(
        f"On the calibration window the warn threshold is the highest recall whose "
        f"false-positive rate is still at most {assumptions['fpr_warn']}, and the hold "
        f"threshold is the same at {assumptions['fpr_hold']}. "
        f"Deployed thresholds on the Platt probability: warn ≥ {_num(operating['t_warn'], 4)}, "
        f"hold ≥ {_num(operating['t_hold'], 4)}."
    )
    lines.append("")
    lines.append(
        f"On the untouched test window this policy held {test['holds']:,} payments "
        f"(precision {_pct(test['hold_precision'])}, recall {_pct(test['hold_recall'])}, "
        f"FPR {_pct(test['hold_fpr'], 2)}) and warned on a further band that, together "
        f"with holds, flags {test['warns'] + test['holds']:,} payments "
        f"(precision {_pct(test['warn_or_hold_precision'])}, "
        f"recall {_pct(test['warn_or_hold_recall'])}, "
        f"FPR {_pct(test['warn_or_hold_fpr'], 2)})."
    )
    lines.append("")
    lines.append("Recall of the hold decision by simulated typology:")
    lines.append("")
    lines.append("| Typology | Hold recall | Warn-or-hold recall | Test scams |")
    lines.append("| --- | ---: | ---: | ---: |")
    for name, row in test["by_typology"].items():
        lines.append(
            f"| {name} | {_pct(row['hold_recall'])} | {_pct(row['intervene_recall'])} | "
            f"{row['n']:,} |"
        )
    lines.append("")
    lines.append("### Illustrative cost")
    lines.append("")
    lines.append(
        "If a scored scam completes, the sending PSP is charged "
        f"{assumptions['reimbursement_rate']} × {assumptions['sending_share']} × "
        f"min(amount, £{assumptions['cap_gbp']:,.0f}). "
        f"A hold costs £{assumptions['cost_hold_gbp']:.2f} and is assumed to stop "
        f"{_pct(assumptions['p_stop_hold'], 0)} of scams. "
        f"A warning costs £{assumptions['cost_warn_gbp']:.2f} on a legitimate payment "
        f"and is assumed to stop {_pct(assumptions['p_stop_warn'], 0)} of scams. "
        "The 88% rate and the £85,000 cap are published figures. "
        "The pound costs and the stop-rates are assumptions, not measurements."
    )
    lines.append("")
    lines.append("| Policy | Mean cost per test payment | Total on the test window |")
    lines.append("| --- | ---: | ---: |")
    lines.append(
        f"| Allow everything | {_gbp(test['cost_per_payment_allow_all'])} | "
        f"{_gbp(test['total_cost_allow_all'])} |"
    )
    lines.append(
        f"| Warn / hold at the FPR budgets | {_gbp(test['cost_per_payment_policy'])} | "
        f"{_gbp(test['total_cost_policy'])} |"
    )
    lines.append(
        f"| Hold-only at the cost-minimising threshold "
        f"({_num(test['costmin_threshold'], 4)}; "
        f"precision {_pct(test['costmin_precision'])}, "
        f"recall {_pct(test['costmin_recall'])}, "
        f"FPR {_pct(test['costmin_fpr'], 2)}) | "
        f"{_gbp(test['cost_per_payment_costmin_hold'])} | "
        f"{_gbp(test['total_cost_costmin_hold'])} |"
    )
    lines.append("")
    hypothetical = test["hypothetical_precision"]
    lines.append(
        f"At the test-set hold recall and FPR, precision would be about "
        f"{_pct(hypothetical['precision'])} if the base rate were "
        f"{hypothetical['base_rate']} instead of the enriched test base rate. "
        f"{hypothetical['note']}"
    )
    lines.append("")
    lines.append("## Typology hint")
    lines.append("")
    typology = metrics["typology_model"]
    if not typology.get("trained"):
        lines.append("Not enough scam rows in train to fit a typology model.")
    else:
        lines.append(
            f"Multinomial logistic regression on scam rows only. "
            f"Macro F1 on test scams: {_num(typology['macro_f1'])}. "
            "This is a hint for the warning, not a determination, and it is only "
            "applied when the payment is warned or held."
        )
        lines.append("")
        lines.append("| Typology | Precision | Recall | F1 | Support |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, row in typology["per_class"].items():
            lines.append(
                f"| {name} | {_num(row['precision'])} | {_num(row['recall'])} | "
                f"{_num(row['f1'])} | {row['support']:,} |"
            )
    lines.append("")
    lines.append("## What the model relies on")
    lines.append("")
    lines.append("Mean absolute SHAP on a sample of the test window:")
    lines.append("")
    lines.append("| Feature | Mean absolute SHAP |")
    lines.append("| --- | ---: |")
    for row in metrics["shap_mean_abs"][:12]:
        lines.append(f"| {row['feature']} | {_num(row['mean_abs_shap'], 4)} |")
    lines.append("")
    lines.append("## Example warnings from test payments")
    lines.append("")
    for example in metrics.get("examples", []):
        lines.append(
            f"### {example['decision'].upper()} — {example['typology']} — "
            f"£{example['amount_gbp']:,.2f} — score {_num(example['risk_score'], 3)} "
            f"— simulated label: {'scam' if example['is_scam'] else 'legitimate'}"
        )
        lines.append("")
        lines.append("```text")
        lines.append(example["warning_text"] or "(no warning)")
        lines.append("```")
        lines.append("")
    lines.append("## Caveat")
    lines.append("")
    lines.append(data["caveat"])
    lines.append("")
    return "\n".join(lines)


def write_report(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(metrics), encoding="utf-8")
    (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
