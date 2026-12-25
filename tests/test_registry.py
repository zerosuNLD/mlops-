import json
from unittest.mock import patch

from app.registry import sync_model_registry


def test_sync_model_registry_is_idempotent(tmp_path, monkeypatch):
    models_root = tmp_path / "models"
    for role in ("champion", "challenger"):
        folder = models_root / role
        folder.mkdir(parents=True)
        (folder / "model_info.json").write_text(
            json.dumps(
                {
                    "run_id": f"{role}-run",
                    "trained_at": "2026-01-01T00:00:00",
                    "weights": {"w_lgb": 1, "w_xgb": 0, "w_cat": 0},
                    "oof_roc_auc_scores": {},
                    "parameters": {"lgb": {}, "xgb": {}, "cat": {}},
                }
            ),
            encoding="utf-8",
        )

    executed = []

    def fake_execute_query(query, params=None):
        executed.append((query, params))
        if "SELECT\n                RUN_ID" in query:
            return []
        return None

    monkeypatch.chdir(tmp_path)
    with patch("app.registry.execute_query", side_effect=fake_execute_query):
        sync_model_registry()

    inserts = [query for query, _ in executed if "INSERT INTO model_versions" in query]
    assert len(inserts) == 2
    assert all("ON CONFLICT (RUN_ID) DO UPDATE" in query for query in inserts)
