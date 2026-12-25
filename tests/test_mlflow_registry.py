from model_training.mlflow_registry import component_name


def test_component_name_uses_configured_prefix(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "CustomerChurn")
    assert component_name("lgb") == "CustomerChurn-lgb"
