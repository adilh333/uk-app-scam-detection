# Model report

Figures in this file were written by `appfraud.pipeline` from the run that produced `artifacts/metrics.json`. They are not hand-typed.

## Data

- Source: `synthetic_paysim_schema`
- Seed: 42
- Customers: 4,000
- Window: 2025-01-06 00:06:41 to 2025-04-05 23:19:58 (90 days)
- In-window payments: 74,406 of which 1,650 are simulated APP scams (2.22%)
- Customers assigned a scam episode: 30.8% (enriched so the model can be estimated; not a UK Faster Payments base rate)

| Typology | Payments |
| --- | ---: |
| purchase | 420 |
| investment | 320 |
| romance | 240 |
| advance_fee | 200 |
| invoice_mandate | 150 |
| impersonation_police_bank | 130 |
| impersonation_other | 120 |
| ceo | 70 |

## Split

Train ends 2025-03-10 07:13:07. Calibration is 2025-03-10 07:13:32 to 2025-03-18 18:55:55. Test is 2025-03-18 18:57:12 to 2025-04-05 23:19:58 (14,882 payments, 329 scams, base rate 2.21%).

LightGBM tree count was chosen by early stopping on the last 15% of the training window, then the model was refit on the full training window with 93 trees. Calibration and thresholds use only the calibration window.

## Ranking on the test window

PR-AUC, recall at a false-positive rate, and precision@k use the raw ranking score (rules points, or `predict_proba` before calibration). Calibration does not change the intended rank order.

| Model | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1% FPR | P@100 | P@500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rules | 0.106 | 0.812 | 8.2% | 11.6% | 29.0% | 11.8% |
| logistic | 0.182 | 0.879 | 13.1% | 17.0% | 41.0% | 17.8% |
| lightgbm | 0.381 | 0.910 | 26.1% | 34.7% | 74.0% | 28.4% |

LightGBM trained without the simulated Confirmation of Payee features has test PR-AUC 0.379 and recall 28.9% at 0.5% FPR, against 0.381 and 26.1% with those features. On this simulated book the CoP draw is not carrying the model. CoP is still simulated conditional on the scenario, so this is not evidence about real Confirmation of Payee.

## Calibration

Deployed probabilities use Platt scaling fit on the calibration window. Test Brier score: raw LightGBM 0.0167, Platt 0.0172, isotonic (not deployed) 0.0168. Platt was chosen before looking at the test window. On this run it did not beat the raw scores on Brier.

| Predicted probability bin | Payments | Mean predicted | Fraction scam |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 14,693 | 0.018 | 1.6% |
| 0.1–0.2 | 74 | 0.136 | 28.4% |
| 0.2–0.3 | 20 | 0.241 | 30.0% |
| 0.3–0.4 | 10 | 0.344 | 30.0% |
| 0.4–0.5 | 8 | 0.467 | 75.0% |
| 0.5–0.6 | 8 | 0.552 | 50.0% |
| 0.6–0.7 | 9 | 0.636 | 66.7% |
| 0.7–0.8 | 10 | 0.750 | 70.0% |
| 0.8–0.9 | 10 | 0.843 | 70.0% |
| 0.9–1.0 | 40 | 0.973 | 100.0% |

## Operating point

On the calibration window the warn threshold is the highest recall whose false-positive rate is still at most 0.02, and the hold threshold is the same at 0.005. Deployed thresholds on the Platt probability: warn ≥ 0.0390, hold ≥ 0.1327.

On the untouched test window this policy held 147 payments (precision 57.1%, recall 25.5%, FPR 0.43%) and warned on a further band that, together with holds, flags 404 payments (precision 31.4%, recall 38.6%, FPR 1.90%).

Recall of the hold decision by simulated typology:

| Typology | Hold recall | Warn-or-hold recall | Test scams |
| --- | ---: | ---: | ---: |
| advance_fee | 1.7% | 8.3% | 60 |
| ceo | 50.0% | 78.6% | 14 |
| impersonation_other | 12.5% | 25.0% | 24 |
| impersonation_police_bank | 50.0% | 65.0% | 20 |
| investment | 73.9% | 89.1% | 46 |
| invoice_mandate | 22.2% | 37.0% | 27 |
| purchase | 1.0% | 6.7% | 104 |
| romance | 64.7% | 100.0% | 34 |

### Illustrative cost

If a scored scam completes, the sending PSP is charged 0.88 × 0.5 × min(amount, £85,000). A hold costs £20.00 and is assumed to stop 80% of scams. A warning costs £1.50 on a legitimate payment and is assumed to stop 20% of scams. The 88% rate and the £85,000 cap are published figures. The pound costs and the stop-rates are assumptions, not measurements.

| Policy | Mean cost per test payment | Total on the test window |
| --- | ---: | ---: |
| Allow everything | £14.03 | £208,742.37 |
| Warn / hold at the FPR budgets | £6.47 | £96,259.35 |
| Hold-only at the cost-minimising threshold (0.0337; precision 28.2%, recall 43.8%, FPR 2.51%) | £5.33 | £79,263.27 |

At the test-set hold recall and FPR, precision would be about 2.9% if the base rate were 0.0005 instead of the enriched test base rate. Illustrative arithmetic only. 0.05% is not a measured Faster Payments APP base rate. It shows how precision moves if recall and the false-positive rate stayed the same at a much rarer base rate.

## Typology hint

Multinomial logistic regression on scam rows only. Macro F1 on test scams: 0.493. This is a hint for the warning, not a determination, and it is only applied when the payment is warned or held.

| Typology | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| advance_fee | 0.373 | 0.367 | 0.370 | 60 |
| ceo | 0.611 | 0.786 | 0.688 | 14 |
| impersonation_other | 0.230 | 0.583 | 0.329 | 24 |
| impersonation_police_bank | 0.692 | 0.450 | 0.545 | 20 |
| investment | 0.686 | 0.761 | 0.722 | 46 |
| invoice_mandate | 0.400 | 0.593 | 0.478 | 27 |
| purchase | 0.619 | 0.250 | 0.356 | 104 |
| romance | 0.400 | 0.529 | 0.456 | 34 |

## What the model relies on

Mean absolute SHAP on a sample of the test window:

| Feature | Mean absolute SHAP |
| --- | ---: |
| max_name_similarity | 2.5216 |
| on_beneficiary_list | 0.7180 |
| log_amount_x_new_payee | 0.2660 |
| amount_to_median_ratio | 0.2376 |
| prior_payments_to_payee | 0.1250 |
| customer_prior_txn_count | 0.0825 |
| amount_zscore | 0.0722 |
| is_new_payee | 0.0507 |
| hour_cos | 0.0429 |
| log_customer_median_amount | 0.0420 |
| days_since_prev_txn | 0.0342 |
| new_payee_name_similarity | 0.0335 |

## Example warnings from test payments

### HOLD — impersonation_police_bank — £4,516.92 — score 0.945 — simulated label: scam

```text
We've paused this payment so you can check it. It looks unusual and could be a scam.

You asked to send £4,516.92.

We noticed:
- The name on this payment is adding to the score.
- The amount is about 50 times your typical payment.
- A payment of this size to a new payee is adding to the score.

The closest scam pattern this resembles is impersonation police bank. The police and your bank will not ask you to move money to a safe account, or to keep a transfer secret. That is a hint for what to check, not a finding.

What to do:
Check the payee using a phone number or website you already know, not one from a message, email, or advert. If someone is rushing you, stop. You can call your bank on the number on the back of your card.

This warning is a prompt to check. It is not a finding that this payment is a scam.
```

### HOLD — invoice_mandate — £1,706.58 — score 0.831 — simulated label: scam

```text
We've paused this payment so you can check it. It looks unusual and could be a scam.

You asked to send £1,706.58.

We noticed:
- The name is very similar to a payee you already have saved.
- The amount is about 4 times your typical payment.
- A payment of this size to a new payee is adding to the score.

The closest scam pattern this resembles is invoice mandate. Invoice and mandate scams send a bill that looks like a supplier you know, but the account number has been changed. Check changes using a phone number you already have on file. That is a hint for what to check, not a finding.

What to do:
Check the payee using a phone number or website you already know, not one from a message, email, or advert. If someone is rushing you, stop. You can call your bank on the number on the back of your card.

This warning is a prompt to check. It is not a finding that this payment is a scam.
```

### HOLD — purchase — £2,139.54 — score 0.596 — simulated label: scam

```text
We've paused this payment so you can check it. It looks unusual and could be a scam.

You asked to send £2,139.54.

We noticed:
- The name on this payment is adding to the score.
- A payment of this size to a new payee is adding to the score.
- The amount is about 3 times your typical payment.

The payment pattern is unusual. That does not by itself mean the payee is dishonest.

What to do:
Check the payee using a phone number or website you already know, not one from a message, email, or advert. If someone is rushing you, stop. You can call your bank on the number on the back of your card.

This warning is a prompt to check. It is not a finding that this payment is a scam.
```

### HOLD — none — £1,437.26 — score 0.868 — simulated label: legitimate

```text
We've paused this payment so you can check it. It looks unusual and could be a scam.

You asked to send £1,437.26.

We noticed:
- The name on this payment is adding to the score.
- The amount is about 5 times your typical payment.
- The model treated prior payments to payee as adding risk.

The closest scam pattern this resembles is investment. Investment scams often start with a small payment and then ask for more, sometimes after showing a profit that is not real. That is a hint for what to check, not a finding.

What to do:
Check the payee using a phone number or website you already know, not one from a message, email, or advert. If someone is rushing you, stop. You can call your bank on the number on the back of your card.

This warning is a prompt to check. It is not a finding that this payment is a scam.
```

## Caveat

These payments are simulated. PaySim's published fraud flag is not UK APP fraud, there is no public Faster Payments APP dataset, and Confirmation of Payee was drawn from a typology-conditional table rather than observed. Do not read the metrics as a production false-positive rate or as evidence the model would generalise to a bank book.
