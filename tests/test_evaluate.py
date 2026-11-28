import numpy as np

from appfraud.model.evaluate import (
    decide,
    precision_at_k,
    precision_from_rates,
    sending_psp_loss,
    threshold_for_fpr,
)


def test_threshold_for_fpr_skips_a_budget_it_cannot_meet():
    labels = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7])
    result = threshold_for_fpr(labels, scores, 0.2)
    assert result["recall"] == 0.0
    assert result["threshold"] > 0.9


def test_threshold_for_fpr_keeps_a_clean_head():
    labels = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.95, 0.9])
    result = threshold_for_fpr(labels, scores, 0.005)
    assert result["recall"] == 1.0
    assert result["fpr"] == 0.0


def test_precision_at_k_and_decisions():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.4])
    assert precision_at_k(labels, scores, 2) == 1.0
    decisions = decide(scores, t_warn=0.3, t_hold=0.8)
    assert list(decisions) == ["allow", "hold", "allow", "warn"]


def test_reimbursement_loss_is_capped_and_shared():
    huge = sending_psp_loss(np.array([200_000.0]))[0]
    capped = sending_psp_loss(np.array([85_000.0]))[0]
    assert huge == capped
    assert capped == 0.88 * 0.5 * 85_000


def test_hypothetical_precision_falls_when_scams_are_rare():
    enriched = precision_from_rates(0.4, 0.005, 0.02)
    rare = precision_from_rates(0.4, 0.005, 0.0005)
    assert rare < enriched
