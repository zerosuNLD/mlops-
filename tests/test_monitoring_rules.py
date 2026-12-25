from app.monitoring_rules import decide_retraining


def test_stable_data_does_not_trigger_retraining():
    result = decide_retraining(
        drift_share=0.10,
        psi=0.10,
        previous_psi=0.10,
        recall=0.85,
        f1_score=0.82,
    )
    assert result == {"retrain_required": False, "reasons": []}


def test_drift_triggers_retraining():
    result = decide_retraining(drift_share=0.35)
    assert result["retrain_required"] is True
    assert "drift_share >= 0.30" in result["reasons"]


def test_psi_requires_two_consecutive_checks():
    assert not decide_retraining(psi=0.25, previous_psi=0.10)["retrain_required"]
    assert decide_retraining(psi=0.25, previous_psi=0.22)["retrain_required"]


def test_bad_performance_triggers_retraining():
    result = decide_retraining(recall=0.60, f1_score=0.65)
    assert result["retrain_required"] is True
    assert "recall < 0.70" in result["reasons"]
    assert "f1_score < 0.70" in result["reasons"]
