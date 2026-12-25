from unittest.mock import patch

from app.logging import log_prediction, log_raw_input


def test_prediction_logging_does_not_raise_when_database_fails():
    with patch("app.logging.execute_query", side_effect=RuntimeError("db unavailable")):
        log_prediction(
            "prediction-id",
            "customer-id",
            "champion",
            "run-id",
            {
                "churn_prediction": "Yes",
                "churn_probability": 0.8,
                "model_predictions": {"lgb": 0.7, "xgb": 0.8, "cat": 0.9},
            },
            {"lgb_infer_time": 1, "xgb_infer_time": 2, "cat_infer_time": 3, "ensemble_infer_time": 4},
            5,
        )


def test_raw_input_logging_does_not_raise_when_database_fails():
    with patch("app.logging.execute_query", side_effect=RuntimeError("db unavailable")):
        log_raw_input(
            "prediction-id",
            "customer-id",
            {
                "Gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "Tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 50,
                "TotalCharges": 600,
            },
        )
