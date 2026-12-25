# Import Libraries
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

# Import ML Libraries
import mlflow
import optuna
import xgboost as xgb
import catboost as cat
import lightgbm as lgb
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# Import Custom Modules
from mlflow_launcher import start_mlflow_server
from hyperparameter_optimizer import run_study, optimize_ensemble_weights
from utils.preprocess import preprocess_and_engineer_feature, split_features_and_target

# Load Environment Variables
load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Churn_Prediction")
TRAIN_DEVICE = os.getenv("TRAIN_DEVICE", "cpu").lower()
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "1"))
ENSEMBLE_TRIALS = int(os.getenv("ENSEMBLE_TRIALS", "500"))


def resolve_dataset(filename):
    """Support both DATA_PATH/file and the repository-root dataset layout."""
    candidates = [Path(DATA_PATH) / filename, Path(filename)]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: {', '.join(map(str, candidates))}"
    )

def main():

    # Start MLflow server
    mlflow_process = start_mlflow_server(TRACKING_URI)

    # Load Dataset
    train_df = pd.read_csv(resolve_dataset("train.csv"))
    print(f"Length of Train dataframe: {len(train_df)}")

    # Preprocess dataset
    train_df = preprocess_and_engineer_feature(train_df)

    # Split train dataframe in (Features, Target)
    X_full, y_full = split_features_and_target(train_df)

    # Initialize Models
    use_gpu = TRAIN_DEVICE == "gpu"
    lgb_model = Pipeline(
        [
            (
                'model', lgb.LGBMClassifier(
                    device = 'gpu' if use_gpu else 'cpu',
                    **({"gpu_platform_id": 0, "gpu_device_id": 0} if use_gpu else {}),
                    verbose = 0
                )
            )
        ]
    )

    xgb_model = Pipeline(
        [
            (
                'model', xgb.XGBClassifier(
                    device = 'cuda' if use_gpu else 'cpu',
                    verbose = 0
                )
            )
        ]
    )

    cat_model = Pipeline(
        [
            (
                'model', cat.CatBoostClassifier(
                    allow_writing_files = False,
                    task_type = 'GPU' if use_gpu else 'CPU',
                    **({"devices": "0"} if use_gpu else {}),
                    verbose = 0,
                    bootstrap_type = 'Bernoulli'
                )
            )
        ]
    )

    # Model Dictionary
    models = {
        'lgb': lgb_model,
        'xgb': xgb_model,
        'cat': cat_model
    }

    # ------------------------------------- MLFLOW Experiment -------------------------------------
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
    try:
        with mlflow.start_run(run_name = "ensemble_weighted"):
            # Hyper-parameter optimization
            best_params = {}
            best_scores = {}
            for name, model in models.items():
                print(f"Started Optuna HP Optimization for {name.upper()} model.")
                study = run_study(base_model = model, model_name = name, X = X_full, y = y_full, n_trials = OPTUNA_TRIALS, cv = 5, seed = 42)
                best_params[name] = study.best_params
                best_scores[name] = study.best_value
                mlflow.log_params({f'{name}_{k}': v for k, v in best_params[name].items()})
                mlflow.log_metric(f'cv_auc_{name}', best_scores[name])
                print("Finished.")
            
            # Create Best Models
            lgb_best = clone(models['lgb'])
            lgb_best.set_params(**{f'model__{k}': v for k, v in best_params['lgb'].items()})
        
            xgb_best = clone(models['xgb'])
            xgb_best.set_params(**{f'model__{k}': v for k, v in best_params['xgb'].items()})
            
            cat_best = clone(models['cat'])
            cat_best.set_params(**{f'model__{k}': v for k, v in best_params['cat'].items()})
        
            # OOF Prediction
            oof_lgb = cross_val_predict(lgb_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            oof_xgb = cross_val_predict(xgb_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            oof_cat = cross_val_predict(cat_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            
            # Optimize Weights
            weight_study = optuna.create_study(direction = 'maximize')
            weight_study.optimize(optimize_ensemble_weights(oof_lgb, oof_xgb, oof_cat, y_full), n_trials = ENSEMBLE_TRIALS, show_progress_bar = True)
        
            w_lgb = weight_study.best_params['w_lgb']
            w_xgb = weight_study.best_params['w_xgb']
            w_cat  = 1 - w_lgb - w_xgb
            oof_ensemble = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
        
            # Fit the final model
            lgb_best.fit(X_full, y_full)
            xgb_best.fit(X_full, y_full)
            cat_best.fit(X_full, y_full)

            # Log all metrics and models
            mlflow.log_metrics(
                {
                    'w_lgb': w_lgb,
                    'w_xgb': w_xgb,
                    'w_cat': w_cat,
                    'oof_auc_lgb': roc_auc_score(y_full, oof_lgb),
                    'oof_auc_xgb': roc_auc_score(y_full, oof_xgb),
                    'oof_auc_cat': roc_auc_score(y_full, oof_cat),
                    'oof_auc_ensemble': roc_auc_score(y_full, oof_ensemble)
                }
            )

            # Log model artifacts     
            mlflow.sklearn.log_model(
                sk_model = lgb_best,
                name = "lgb_model"
            )
            mlflow.sklearn.log_model(
                sk_model = xgb_best,
                name = "xgb_model"
            )
            mlflow.sklearn.log_model(
                sk_model = cat_best,
                name = "cat_model"
            )
            print("Training DONE!!!")
            
    except Exception as e:
        print(f"Training failed: {e}")
        mlflow.end_run(status = "FAILED")
        raise
    
    if mlflow_process:
        mlflow_process.terminate()
        print("MLflow stopped.")

if(__name__ == "__main__"):
    main()
