"""Load the trained bundle and score one payment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from appfraud.config import FEATURE_COLUMNS, artifact_dir
from appfraud.data.features import derive_model_features
from appfraud.model.evaluate import decide
from appfraud.model.explain import positive_class_shap, reasons_from_shap
from appfraud.model.train import PlattCalibrator
from appfraud.warnings.generate import build_warning


@dataclass
class ScoreResult:
    risk_score: float
    raw_score: float
    decision: str
    reasons: list[dict]
    suggested_typology: str | None
    typology_confidence: float | None
    warning_text: str | None
    warning_source: str | None
    threshold_warn: float
    threshold_hold: float
    model_version: str


@dataclass
class Runtime:
    model: object
    calibrator: PlattCalibrator
    typology_model: object | None
    typology_scaler: object | None
    feature_columns: list[str]
    t_warn: float
    t_hold: float
    model_version: str
    explainer: object | None = field(default=None)


def load_runtime(path: Path | None = None) -> Runtime:
    directory = path or artifact_dir()
    bundle_path = directory / "runtime.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"No trained model at {bundle_path}. Run `python -m appfraud.pipeline` first."
        )
    bundle = joblib.load(bundle_path)
    return Runtime(
        model=bundle["model"],
        calibrator=bundle["calibrator"],
        typology_model=bundle.get("typology_model"),
        typology_scaler=bundle.get("typology_scaler"),
        feature_columns=list(bundle.get("feature_columns") or FEATURE_COLUMNS),
        t_warn=float(bundle["t_warn"]),
        t_hold=float(bundle["t_hold"]),
        model_version=str(bundle["model_version"]),
    )


def _explain(runtime: Runtime, matrix: pd.DataFrame, row: pd.Series) -> list[dict]:
    import shap

    if runtime.explainer is None:
        runtime.explainer = shap.TreeExplainer(runtime.model)
    values = positive_class_shap(runtime.explainer.shap_values(matrix))
    return reasons_from_shap(runtime.feature_columns, values[0], row)


def _typology(runtime: Runtime, matrix: pd.DataFrame) -> tuple[str | None, float | None]:
    if runtime.typology_model is None or runtime.typology_scaler is None:
        return None, None
    transformed = runtime.typology_scaler.transform(matrix)
    probabilities = runtime.typology_model.predict_proba(transformed)[0]
    index = int(np.argmax(probabilities))
    return str(runtime.typology_model.classes_[index]), float(probabilities[index])


def score_payment(runtime: Runtime, parts: dict) -> ScoreResult:
    """Score one payment. `parts` holds raw fields and history aggregates."""
    frame = derive_model_features(pd.DataFrame([parts]))
    matrix = frame.loc[:, runtime.feature_columns].astype(float)
    raw = float(runtime.model.predict_proba(matrix)[:, 1][0])
    calibrated = float(np.clip(runtime.calibrator.predict(np.array([raw]))[0], 0.0, 1.0))
    decision = str(decide(np.array([calibrated]), runtime.t_warn, runtime.t_hold)[0])
    reasons = _explain(runtime, matrix, frame.iloc[0])
    typology, confidence = (None, None)
    if decision != "allow":
        typology, confidence = _typology(runtime, matrix)
    warning, source = build_warning(
        decision=decision,
        reasons=reasons,
        amount_gbp=float(parts["amount_gbp"]),
        suggested_typology=typology,
        typology_confidence=confidence,
    )
    return ScoreResult(
        risk_score=calibrated,
        raw_score=raw,
        decision=decision,
        reasons=reasons,
        suggested_typology=typology,
        typology_confidence=confidence,
        warning_text=warning,
        warning_source=source,
        threshold_warn=runtime.t_warn,
        threshold_hold=runtime.t_hold,
        model_version=runtime.model_version,
    )
