# Explainable APP scam detection for UK Faster Payments

Portfolio project by **Adil Hussain** (MSc AI, NLP and LLM focus), built for UK bank and fintech roles.

A customer authorises a Faster Payment. The money has gone. Since 7 October 2024 the sending payment service provider (PSP) has to reimburse most authorised push payment (APP) scam victims, then recover half of that from the receiving PSP. This repo is a decision-support model for that moment: score the payment, explain the score, and, when the score is high enough, show a plain-English warning or hold it for review.

It is a research prototype trained on **simulated** payments. It is not a live control, and it is not a basis for refusing a reimbursement.

## The problem

APP fraud is the customer being talked into sending the money themselves. UK Finance’s [Annual Fraud Report 2026](https://www.ukfinance.org.uk/system/files/2026-06/UK%20Finance%20Annual%20Fraud%20Report%202026.pdf) (covering 2025) reports:

| | 2024 | 2025 | Change |
| --- | ---: | ---: | ---: |
| Authorised (APP) losses | £484.0m | £576.4m | +19% |
| Authorised cases | 231,474 | 248,070 | +7% |
| Unauthorised losses | £744.2m | £703.4m | −5% |
| All payment fraud losses | £1,228.2m | £1,279.8m | +4% |

Losses are gross (before money later recovered). Cases are incidents where a loss occurred. The same report’s appendix gives the eight APP categories for 2025:

| UK Finance category | Losses | Cases |
| --- | ---: | ---: |
| Investment | £221.5m | 14,893 |
| Purchase | £118.1m | 175,809 |
| Advance fee | £58.4m | 24,080 |
| Impersonation: police/bank | £55.5m | 6,016 |
| Invoice and mandate | £41.3m | 2,305 |
| Romance | £39.2m | 6,335 |
| Impersonation: other | £36.9m | 18,435 |
| CEO | £5.6m | 197 |

Purchase scams were 71% of APP cases and had the lowest average case value (£671). Investment scams were the largest loss. The [press release](https://www.ukfinance.org.uk/news-and-insight/press-release/fraud-report-2026-press-release) says 66% of APP cases started online (32% of losses) and 17% started in telecommunications (28% of losses).

The Payment Systems Regulator’s reimbursement requirement has been in force since **7 October 2024** ([PS25/5](https://www.psr.org.uk/media/rhelv4op/ps25-5-app-scams-reimbursement-consolidated-policy-statement-may-2025.pdf), consolidating the policy):

- It covers Faster Payments and CHAPS. It does not cover international payments, civil disputes, or payments made for an unlawful purpose.
- The sending PSP reimburses the consumer, generally within five business days. The maximum level is **£85,000** per claim ([PS24/7](https://www.psr.org.uk/publications/policy-statements/ps247-faster-payments-app-scams-reimbursement-requirement-confirming-the-maximum-level-of-reimbursement/)). The PSR said that cap would fully cover 99.8% of in-scope Faster Payments APP scams by volume and 90% by value.
- The receiving PSP must pay the sending PSP **50%** of the reimbursement.
- Firms may apply a claim excess of at most £100. The excess, and the “consumer standard of caution” (gross negligence) exception, **must not** be applied to a vulnerable consumer.
- UK Finance says that in the first year of the rules, **88%** of in-scope APP losses were reimbursed.

The product decision below is written from the sending PSP’s side of that 50% share.

## Why the data is simulated

There is no public dataset of UK bank APP payments. [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) (Lopez-Rojas, Elmir and Axelsson, 2016) is a mobile-money simulator. Its `isFraud` flag is not APP fraud, and its amounts are not pounds.

Two consequences:

1. `scripts/download_paysim.py` will fetch the Kaggle extract if `KAGGLE_USERNAME` and `KAGGLE_KEY` are set, or if you pass `--url`. GitHub Actions has neither, so the download exits without pretending to have succeeded. `src/appfraud/data/paysim.py` can overlay typology labels and a simulated Confirmation of Payee result onto a real extract. That path is for experiments. **It is not the source of the metrics below.**
2. The published run uses a seeded generator (`seed=42`) that writes the PaySim columns (`step`, `type`, `amount`, `nameOrig`, `nameDest`, balances, `isFraud`, `isFlaggedFraud`) and then a UK Faster Payments view: GBP amounts, `dd-dd-dd` sort codes, 8-digit account numbers, timestamps, and APP typology labels on the scam rows. Sort codes are hashes of fictional payee ids. They are not real bank identifiers.

The generator is deliberately enriched. In the published run, 30.8% of customers experience one scam episode and **2.22%** of in-window payments are scams (1,650 of 74,406). Real Faster Payments APP rates are far lower. Confirmation of Payee is drawn from a table in `src/appfraud/config.py`, conditional on the scenario, not observed. Purchase, investment and romance scams mostly share the same CoP distribution as an ordinary new payee, because those scams often use an account whose name matches the story. A minority of legitimate payments are also new, large, overnight, or paid to a name that looks like a saved beneficiary (a genuine account change, a relative, a tradesperson paid in instalments).

Sample rows are in `data/sample/`. Regenerate everything with `make pipeline`.

## Architecture

```mermaid
flowchart LR
  subgraph data [Data]
    G[Seeded PaySim-schema generator]
    F[Point-in-time features]
  end
  subgraph model [Model]
    R[Rules and logistic baselines]
    L[LightGBM]
    P[Platt calibration]
    S[SHAP]
  end
  subgraph serve [Product]
    A[FastAPI /score]
    D[Streamlit dashboard]
    W[Warning text]
  end
  G --> F --> R
  F --> L --> P --> S
  P --> A
  S --> W --> A
  P --> D
  S --> D
```

Features use only earlier payments for that customer, plus the payee’s earlier payers. The label, the typology, and the customer id are not model inputs. The split is by time: train through 10 March 2025, calibration 10–18 March, test 18 March–5 April (14,882 payments, 329 scams). LightGBM’s tree count (93) was chosen by early stopping on the last 15% of the training window, then the model was refit on the whole training window. Thresholds were chosen only on the calibration window.

`scale_pos_weight` is off. At a 2% scam rate it made average precision peak at the first tree. Probabilities come from Platt scaling fit on the calibration window. That choice was fixed before looking at the test set. On this test set it did not improve Brier score (raw 0.0167, Platt 0.0172, isotonic 0.0168).

## Results from the published run

These numbers are copied from `reports/model_report.md`, which the training script wrote from `artifacts/metrics.json`. Recompute them with `make pipeline`. Do not treat them as a production false-positive rate.

Test window, ranking metrics on the raw score:

| Model | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1% FPR | Precision@50 | Precision@100 | Precision@500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 0.106 | 0.812 | 8.2% | 11.6% | 32% | 29% | 11.8% |
| Logistic regression | 0.182 | 0.879 | 13.1% | 17.0% | 58% | 41% | 17.8% |
| LightGBM | 0.381 | 0.910 | 26.1% | 34.7% | 94% | 74% | 28.4% |

![Test precision-recall](artifacts/figures/pr_curve.png)

A second LightGBM trained without the simulated CoP features has test PR-AUC **0.379** and recall **28.9%** at 0.5% FPR. On this book the CoP draw is not carrying the model. That is not a finding about real Confirmation of Payee.

The deployed policy uses the Platt probability. On the calibration window, **warn** is the tightest threshold whose false-positive rate is still at most 2%, and **hold** is the same at 0.5%.

| | Threshold | Test payments | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hold | ≥ 0.1327 | 147 | 57.1% | 25.5% | 0.43% |
| Warn or hold | ≥ 0.0390 | 404 | 31.4% | 38.6% | 1.90% |

Hold recall is not uniform, which is the point of the exercise. On the test window:

| Typology | Hold recall | Warn-or-hold recall | Test scams |
| --- | ---: | ---: | ---: |
| Investment | 73.9% | 89.1% | 46 |
| Romance | 64.7% | 100% | 34 |
| CEO | 50.0% | 78.6% | 14 |
| Impersonation: police/bank | 50.0% | 65.0% | 20 |
| Invoice and mandate | 22.2% | 37.0% | 27 |
| Impersonation: other | 12.5% | 25.0% | 24 |
| Advance fee | 1.7% | 8.3% | 60 |
| Purchase | 1.0% | 6.7% | 104 |

Purchase scams, the bulk of real UK cases, are mostly ordinary-looking transfers to a new account. A model that claims to catch them at a 0.5% false-positive rate on this kind of data is overfitting the generator. This one does not.

### What a miss costs, illustratively

If a scored scam completes, the sending PSP is charged `0.88 × 0.5 × min(amount, £85,000)`. The 88% and the cap are the published figures above. A hold is assumed to cost £20 and to stop 80% of scams it catches. A warning is assumed to cost £1.50 on a legitimate payment and to stop 20% of scams. Those three operating numbers are assumptions, not measurements. The optional £100 excess is ignored, as is the gross-negligence exception.

| Policy, evaluated on the test window | Mean cost per payment | Total |
| --- | ---: | ---: |
| Allow everything | £14.03 | £208,742 |
| Warn / hold at the FPR budgets | £6.47 | £96,259 |
| Hold-only at the cost-minimising threshold (0.0337) | £5.33 | £79,263 |

The cheaper policy holds 510 payments at **28.2% precision, 43.8% recall and 2.51% FPR**. It is cheaper under these assumptions because missed high-value scams dominate £20 of review time. It also blows the 0.5% review budget. The deployed policy is the one you can staff. The cost-minimising one is there to show the trade.

If the same hold recall (25.5%) and FPR (0.43%) held at a base rate of 0.05%, precision would fall to about **2.9%**. That 0.05% is arithmetic, not a measured Faster Payments rate. It is there so a 57% precision on an enriched sample is not mistaken for a production queue.

### Explanations

Mean absolute SHAP on 2,000 test payments. The largest contributions are the payee name versus the saved list, whether the payee is already saved, the amount relative to the customer’s own history, and the amount when the payee is new.

![SHAP summary](artifacts/figures/shap_summary.png)

The warning is a template. It says the payment could be a scam, lists the reasons that pushed the score up, and, if a typology model is confident enough, names the closest pattern as a hint. It does not tell the customer the payment is a scam. Set `WARNING_LLM=openai` and `OPENAI_API_KEY` (optional `OPENAI_MODEL`) to rewrite the same facts, or `WARNING_LLM=hf` and `WARNING_HF_MODEL` if `transformers` is installed. If that call fails, or is not configured, the template is what the customer sees.

A multinomial logistic regression, fit only on scam rows in train, has macro F1 **0.493** on test scams. It is applied only after a warn or a hold. On a false positive it will still name a typology. That can send someone down the wrong checklist. The copy says it is a hint.

## How to run

Python 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src

make pipeline    # regenerate data, model, metrics, report
make test
make lint
make api         # http://localhost:8000/docs
make dashboard   # http://localhost:8501
```

Docker serves the API from the committed artifacts:

```bash
docker build -t app-scam-check .
docker run --rm -p 8000:8000 app-scam-check
```

Score one payment (history aggregates are what a feature store would already have):

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "amount_gbp": 86,
  "timestamp": "2025-03-04T11:20:00",
  "account_open_date": "2021-06-01T00:00:00",
  "cop_result": "match",
  "is_new_payee": false,
  "on_beneficiary_list": true,
  "prior_payments_to_payee": 14,
  "customer_median_amount": 82,
  "customer_amount_std": 12,
  "customer_prior_txn_count": 60,
  "txn_count_1h": 0,
  "txn_count_24h": 0,
  "txn_count_7d": 2,
  "amount_sum_24h": 0,
  "days_since_prev_txn": 6,
  "payee_prior_payers": 800,
  "max_name_similarity": 0.98,
  "is_micro_business": false,
  "is_known_biller": true,
  "balance_before_gbp": 2400,
  "payee_sort_code": "04-12-88",
  "payee_account_number": "10293847",
  "payee_name": "Harbour Water"
}'
```

`cop_result` is `match`, `close_match`, or `no_match`. Real CoP also returns “unable to check” ([Pay.UK](https://www.wearepay.uk/what-we-do/overlay-services/confirmation-of-payee/faqs/)); this API does not. `customer_amount_std` is the population standard deviation of prior amounts. Median and z-score are ignored until the customer has three prior payments. Decisions are `allow`, `warn`, or `hold`.

The dashboard scores a saved bill (this run: allow, about 1.5%), a held backtest payment, and a payment the policy allowed. The queue and the charts read the same artifacts.

## Dashboard

Scored live against the committed model.

A saved biller, in line with the customer's usual amount, is allowed. The probability is about 1.5%, under the 3.9% warn threshold.

![Allow a saved energy bill](docs/screenshots/01_score_allow.png)

A held backtest payment (simulated investment scam, £4,846.75, score about 98%) shows the reasons and the customer warning. The warning says the payment could be a scam. It does not say that it is one.

![Hold a backtest payment](docs/screenshots/02_score_hold.png)

The hold queue has the 147 test payments at or above the hold threshold, with simulated labels visible to the reviewer and not to the customer. Several rows are legitimate payments the policy held.

![Flagged queue](docs/screenshots/03_queue.png)

Model page, same numbers as the table above.

![Model performance](docs/screenshots/04_metrics.png)

## Limitations and ethics

- **Simulated labels.** Performance will not transfer to a bank’s book. The scam rate is enriched. CoP, typology, and the behavioural patterns were written into the generator. The ablation above is the check on CoP. Purchase-scam recall is the check on whether the model only catches the obvious series.
- **False positives are not free.** A hold on a house deposit, a car, a gift, a carer paying a new support worker, or someone moving money to get to safety is harm. A 0.5% false-positive budget is still a lot of legitimate payments at Faster Payments volumes. The hypothetical precision at a rarer base rate is the reminder.
- **Vulnerable customers.** Thin history, night-time payments, and a new payee will score higher. Those are also patterns of new-to-country customers, shift workers, and people in crisis. This model does not use age, gender, ethnicity, or postcode, and it should not be used to infer vulnerability or to apply the consumer standard of caution. Under the PSR, that exception and the £100 excess must not be applied to a vulnerable consumer. The FCA’s [guidance on vulnerable customers](https://www.fca.org.uk/publications/finalised-guidance/fg21-1-guidance-firms-fair-treatment-vulnerable-customers) and the [Consumer Duty](https://www.fca.org.uk/firms/consumer-duty) both sit on top of this: foreseeable harm includes missing a scam and blocking a payment someone needs, and the warning has to be understandable. This repo is not legal advice.
- **The warning can be wrong.** Typology text on a false positive is a bad checklist. A person reviews holds. The model does not decide reimbursement.
- **Bias in the generator is bias in the model.** Name similarity dominates the SHAP chart because the generator makes some invoice scams, and some genuine account changes, look alike. A production model needs monitoring by segment, not a single PR-AUC.
- **No customer-level graph, device, or mule consortium.** Real controls use Confirmation of Payee reason codes, inbound mule signals, and the payment journey. Those are out of scope here.

## Layout

```
src/appfraud/          generator, features, models, warnings, API, dashboard
artifacts/             committed model, metrics, test scores, figures
reports/model_report.md
data/sample/           small PaySim-schema and FPS samples
tests/                 features, metrics recomputed from saved scores, API
.github/workflows/ci.yml
```

CI lints and runs the tests on pull requests and pushes. It does not retrain the full model and it has no scheduled jobs.
