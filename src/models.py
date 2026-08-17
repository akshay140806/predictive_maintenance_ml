"""
Model Architectures and Factory for Industrial Predictive Maintenance.
Supports Gradient Boosted Trees (XGBoost, LightGBM), Ensemble Baselines,
and hyperparameter tuning via Optuna.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
import joblib


class PredictiveMaintenanceModelSuite:
    """
    Unified manager for RUL Regression and Fault Mode Classification models.
    """

    SUPPORTED_MODELS = ["xgboost", "lightgbm", "random_forest", "gradient_boosting"]

    @staticmethod
    def get_rul_regressor(model_type: str = "xgboost", params: Optional[Dict[str, Any]] = None):
        """Builds a regression model for Remaining Useful Life (RUL) estimation."""
        params = params or {}
        model_type = model_type.lower()

        if model_type == "xgboost":
            default_params = {
                "n_estimators": 250,
                "learning_rate": 0.04,
                "max_depth": 6,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "random_state": 42,
                "n_jobs": -1
            }
            default_params.update(params)
            return XGBRegressor(**default_params)

        elif model_type == "lightgbm":
            default_params = {
                "n_estimators": 250,
                "learning_rate": 0.04,
                "num_leaves": 31,
                "subsample": 0.85,
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1
            }
            default_params.update(params)
            return LGBMRegressor(**default_params)

        elif model_type == "random_forest":
            default_params = {
                "n_estimators": 150,
                "max_depth": 14,
                "random_state": 42,
                "n_jobs": -1
            }
            default_params.update(params)
            return RandomForestRegressor(**default_params)

        elif model_type == "gradient_boosting":
            default_params = {
                "n_estimators": 180,
                "learning_rate": 0.05,
                "max_depth": 5,
                "random_state": 42
            }
            default_params.update(params)
            return GradientBoostingRegressor(**default_params)

        else:
            raise ValueError(f"Unsupported model type: {model_type}. Must be one of {PredictiveMaintenanceModelSuite.SUPPORTED_MODELS}")

    @staticmethod
    def get_fault_classifier(model_type: str = "xgboost", params: Optional[Dict[str, Any]] = None):
        """Builds a multi-class classification model for Fault Mode identification."""
        params = params or {}
        model_type = model_type.lower()

        if model_type == "xgboost":
            default_params = {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 5,
                "objective": "multi:softprob",
                "random_state": 42,
                "n_jobs": -1
            }
            default_params.update(params)
            return XGBClassifier(**default_params)

        elif model_type == "lightgbm":
            default_params = {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1
            }
            default_params.update(params)
            return LGBMClassifier(**default_params)

        else:
            default_params = {
                "n_estimators": 150,
                "max_depth": 10,
                "random_state": 42,
                "n_jobs": -1
            }
            default_params.update(params)
            return RandomForestClassifier(**default_params)

    @staticmethod
    def save_pipeline(model_obj: Any, feature_names: list, metadata: dict, filepath: str):
        """Persists trained model along with its feature schema and metrics."""
        payload = {
            "model": model_obj,
            "feature_names": feature_names,
            "metadata": metadata
        }
        joblib.dump(payload, filepath)
        print(f"[Model Registry] Successfully saved model to {filepath}")

    @staticmethod
    def load_pipeline(filepath: str) -> Dict[str, Any]:
        """Loads serialized model pipeline and metadata."""
        return joblib.load(filepath)
