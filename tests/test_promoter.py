from model_training import promoter


def test_candidate_is_promoted_when_quality_gate_and_auc_pass(monkeypatch):
    metrics = {
        "candidate": {"run_id": "candidate", "roc_auc": 0.90, "recall": 0.80, "f1_score": 0.78},
        "champion": {"run_id": "champion", "roc_auc": 0.88, "recall": 0.75, "f1_score": 0.74},
    }
    monkeypatch.setattr(promoter, "evaluate_ensemble", lambda *_: metrics.pop("candidate" if metrics.get("candidate") else "champion"))
    monkeypatch.setattr(promoter, "_replace_model_artifacts", lambda *_: None)

    result = promoter.promote_if_better("candidate", "champion")

    assert result["promoted"] is True


def test_candidate_is_rejected_when_auc_is_not_better(monkeypatch):
    values = iter([
        {"run_id": "candidate", "roc_auc": 0.80, "recall": 0.80, "f1_score": 0.78},
        {"run_id": "champion", "roc_auc": 0.88, "recall": 0.75, "f1_score": 0.74},
    ])
    monkeypatch.setattr(promoter, "evaluate_ensemble", lambda *_: next(values))

    result = promoter.promote_if_better("candidate", "champion")

    assert result["promoted"] is False
    assert "candidate ROC-AUC is not better" in result["reasons"]
