"""FastAPI scoring service.

`POST /score` takes one Faster Payment plus the history aggregates a feature
store would already have computed. It returns a calibrated probability, an
allow / warn / hold decision, the SHAP reasons, and the customer warning.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from appfraud.config import artifact_dir
from appfraud.scoring import Runtime, load_runtime, score_payment

app = FastAPI(
    title="APP scam check",
    summary="Explainable authorised push-payment scoring for UK Faster Payments-style payments.",
    version="0.1.0",
)

_SORT_CODE = re.compile(r"^\d{2}-\d{2}-\d{2}$")
_ACCOUNT = re.compile(r"^\d{8}$")
_RUNTIME: Runtime | None = None


class ScoreRequest(BaseModel):
    amount_gbp: float = Field(gt=0, le=1_000_000, examples=[4200])
    timestamp: datetime
    account_open_date: datetime
    cop_result: Literal["match", "close_match", "no_match"]
    is_new_payee: bool
    on_beneficiary_list: bool
    prior_payments_to_payee: int = Field(ge=0)
    customer_median_amount: float = Field(ge=0)
    customer_amount_std: float = Field(ge=0)
    customer_prior_txn_count: int = Field(ge=0)
    txn_count_1h: int = Field(ge=0)
    txn_count_24h: int = Field(ge=0)
    txn_count_7d: int = Field(ge=0)
    amount_sum_24h: float = Field(ge=0)
    days_since_prev_txn: float = Field(ge=0, le=30)
    payee_prior_payers: int = Field(ge=0)
    max_name_similarity: float = Field(ge=0, le=1)
    is_micro_business: bool = False
    is_known_biller: bool = False
    balance_before_gbp: float = Field(ge=0)
    payee_sort_code: str | None = Field(default=None, examples=["20-45-87"])
    payee_account_number: str | None = None
    payee_name: str | None = None

    @field_validator("payee_sort_code")
    @classmethod
    def _sort_code(cls, value: str | None) -> str | None:
        if value is not None and not _SORT_CODE.match(value):
            raise ValueError("payee_sort_code must look like 12-34-56")
        return value

    @field_validator("payee_account_number")
    @classmethod
    def _account(cls, value: str | None) -> str | None:
        if value is not None and not _ACCOUNT.match(value):
            raise ValueError("payee_account_number must be 8 digits")
        return value


class ReasonModel(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    text: str


class ScoreResponse(BaseModel):
    risk_score: float
    raw_score: float
    decision: Literal["allow", "warn", "hold"]
    reasons: list[ReasonModel]
    suggested_typology: str | None
    typology_confidence: float | None
    warning_text: str | None
    warning_source: str | None
    threshold_warn: float
    threshold_hold: float
    model_version: str
    payee_sort_code: str | None = None
    payee_account_number: str | None = None
    payee_name: str | None = None


def _runtime() -> Runtime:
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = load_runtime()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _RUNTIME


@app.get("/health")
def health() -> dict:
    directory = artifact_dir()
    return {
        "status": "ok",
        "model_loaded": (directory / "runtime.joblib").exists(),
        "artifacts": str(directory),
    }


@app.get("/")
def root() -> dict:
    return {
        "service": "APP scam check",
        "score": "/score",
        "docs": "/docs",
        "note": "Scores are from a model trained on simulated Faster Payments, not live bank data.",
    }


@app.get("/metrics")
def metrics() -> dict:
    path = artifact_dir() / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="metrics.json is missing. Train the model first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/queue")
def queue(decision: str | None = None, limit: int = 50) -> dict:
    path = artifact_dir() / "test_queue.csv"
    if not path.exists():
        raise HTTPException(status_code=503, detail="test_queue.csv is missing. Train the model first.")
    frame = pd.read_csv(path)
    if decision:
        frame = frame[frame["decision"] == decision]
    limit = max(1, min(limit, 200))
    records = frame.head(limit).to_dict(orient="records")
    return {"count": int(len(frame)), "returned": len(records), "payments": records}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    runtime = _runtime()
    parts = request.model_dump()
    result = score_payment(runtime, parts)
    return ScoreResponse(
        risk_score=result.risk_score,
        raw_score=result.raw_score,
        decision=result.decision,  # type: ignore[arg-type]
        reasons=[ReasonModel(**reason) for reason in result.reasons],
        suggested_typology=result.suggested_typology,
        typology_confidence=result.typology_confidence,
        warning_text=result.warning_text,
        warning_source=result.warning_source,
        threshold_warn=result.threshold_warn,
        threshold_hold=result.threshold_hold,
        model_version=result.model_version,
        payee_sort_code=request.payee_sort_code,
        payee_account_number=request.payee_account_number,
        payee_name=request.payee_name,
    )
