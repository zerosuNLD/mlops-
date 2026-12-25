"""Small MLflow Registry adapter for the weighted ensemble components."""

import os

import mlflow


COMPONENTS = ("lgb", "xgb", "cat")


def component_name(component):
    if component not in COMPONENTS:
        raise ValueError(f"Unknown ensemble component: {component}")
    return f"{os.getenv('MLFLOW_MODEL_NAME', 'ChurnEnsemble')}-{component}"


def register_run_components(run_id):
    """Register all sklearn artifacts from a run and assign candidate aliases."""
    client = mlflow.tracking.MlflowClient()
    versions = {}
    for component in COMPONENTS:
        name = component_name(component)
        model = mlflow.register_model(f"runs:/{run_id}/{component}_model", name)
        client.set_registered_model_alias(name, "candidate", model.version)
        versions[component] = int(model.version)
    return versions


def promote_run_components(run_id, alias="champion"):
    """Assign a stable alias to the versions belonging to a training run."""
    client = mlflow.tracking.MlflowClient()
    versions = {}
    for component in COMPONENTS:
        name = component_name(component)
        matches = client.search_model_versions(f"name='{name}'")
        matching = [item for item in matches if item.run_id == run_id]
        if not matching:
            raise ValueError(f"No registered {name} version found for run {run_id}")
        version = max(matching, key=lambda item: int(item.version))
        client.set_registered_model_alias(name, alias, version.version)
        versions[component] = int(version.version)
    return versions


def promote_registered_version(version, alias="champion"):
    """Point every component alias to the explicitly selected version."""
    client = mlflow.tracking.MlflowClient()
    versions = {}
    for component in COMPONENTS:
        name = component_name(component)
        client.get_model_version(name, str(version))
        client.set_registered_model_alias(name, alias, str(version))
        versions[component] = int(version)
    return versions


def load_component(component, alias="champion"):
    """Load one ensemble component using its MLflow model alias."""
    return mlflow.sklearn.load_model(f"models:/{component_name(component)}@{alias}")
