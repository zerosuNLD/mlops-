"""Pure retraining rules so they can be tested without PostgreSQL or FastAPI."""

DRIFT_SHARE_THRESHOLD = 0.30
PSI_THRESHOLD = 0.20
RECALL_THRESHOLD = 0.70
F1_THRESHOLD = 0.70


def decide_retraining(
    drift_share=None,
    psi=None,
    previous_psi=None,
    recall=None,
    f1_score=None,
):
    reasons = []

    if drift_share is not None and drift_share >= DRIFT_SHARE_THRESHOLD:
        reasons.append("drift_share >= 0.30")
    if (
        psi is not None
        and previous_psi is not None
        and psi > PSI_THRESHOLD
        and previous_psi > PSI_THRESHOLD
    ):
        reasons.append("psi > 0.20 for 2 consecutive checks")
    if recall is not None and recall < RECALL_THRESHOLD:
        reasons.append("recall < 0.70")
    if f1_score is not None and f1_score < F1_THRESHOLD:
        reasons.append("f1_score < 0.70")

    return {
        "retrain_required": bool(reasons),
        "reasons": reasons,
    }
