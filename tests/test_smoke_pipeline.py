import pandas as pd
from fastapi.testclient import TestClient

from appfraud.api import main as api
from appfraud.model.evaluate import average_precision
from appfraud.pipeline import PART_COLUMNS, run_pipeline
from appfraud.scoring import load_runtime, score_payment


def test_small_pipeline_writes_finite_metrics(tmp_path, monkeypatch):
    metrics = run_pipeline(
        out_dir=tmp_path,
        n_customers=80,
        n_days=28,
        seed=3,
        fast=True,
        write_samples=False,
    )
    for name in ("rules", "logistic", "lightgbm"):
        score = metrics["models"][name]["pr_auc"]
        assert 0.0 <= score <= 1.0
    assert (tmp_path / "runtime.joblib").exists()
    assert (tmp_path / "test_predictions.csv").exists()
    assert (tmp_path / "metrics.json").exists()
    # Ranking metrics in the file match the saved scores.

    predicted = pd.read_csv(tmp_path / "test_predictions.csv")
    recomputed = average_precision(
        predicted["is_scam"].to_numpy(),
        predicted["score_raw_lightgbm"].to_numpy(),
    )
    assert abs(recomputed - metrics["models"]["lightgbm"]["pr_auc"]) < 1e-9

    monkeypatch.setenv("APPFRAUD_ARTIFACTS", str(tmp_path))
    api._RUNTIME = None
    client = TestClient(api.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    rejected = client.post("/score", json={"amount_gbp": -1})
    assert rejected.status_code == 422

    queue = pd.read_csv(tmp_path / "test_queue.csv").iloc[0]
    payload = {}
    for column in PART_COLUMNS:
        value = queue[column]
        if pd.isna(value):
            value = 0
        if column in {"timestamp", "account_open_date"}:
            value = str(value)
        payload[column] = value if not hasattr(value, "item") else value.item()
    scored = client.post("/score", json=payload)
    assert scored.status_code == 200, scored.text
    body = scored.json()
    assert body["decision"] in {"allow", "warn", "hold"}
    assert 0.0 <= body["risk_score"] <= 1.0
    direct = score_payment(load_runtime(tmp_path), payload)
    assert direct.decision == body["decision"]
