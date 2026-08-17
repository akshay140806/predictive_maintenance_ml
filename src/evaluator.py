"""
Model Evaluation and Industrial Performance Metrics Suite.
Computes standard statistical metrics (RMSE, MAE, R²) and specialized
asymmetric PHM operational risk scores.
"""

from typing import Dict, Any
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)


class IndustrialEvaluator:
    """
    Comprehensive evaluation suite for machinery remaining life and fault classification.
    """

    @staticmethod
    def phm_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        NASA PHM 2008 asymmetric penalty function:
        Penalizes late predictions (d > 0, predicting failure after it happens) 
        much more severely than early predictions (d < 0).
        """
        d = y_pred - y_true
        scores = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
        return float(np.sum(scores))

    @classmethod
    def evaluate_rul_regression(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculates regression metrics for RUL estimation."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Avoid division by zero in MAPE
        mask = y_true > 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0 if np.any(mask) else 0.0
        phm_score = cls.phm_asymmetric_score(y_true, y_pred)

        return {
            "MAE_cycles": round(float(mae), 3),
            "RMSE_cycles": round(float(rmse), 3),
            "R2_Score": round(float(r2), 4),
            "MAPE_pct": round(float(mape), 2),
            "NASA_PHM_Score": round(float(phm_score), 2)
        }

    @staticmethod
    def evaluate_fault_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculates classification metrics for multi-class fault mode detection."""
        acc = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)

        report = classification_report(y_true, y_pred, zero_division=0)

        return {
            "Accuracy": round(float(acc), 4),
            "F1_Macro": round(float(f1_macro), 4),
            "F1_Weighted": round(float(f1_weighted), 4),
            "Precision_Weighted": round(float(prec), 4),
            "Recall_Weighted": round(float(rec), 4),
            "Report": report
        }

    @staticmethod
    def print_benchmark_table(model_name: str, rul_metrics: Dict[str, float], fault_metrics: Dict[str, Any]):
        """Renders an ASCII benchmark summary table."""
        print("\n" + "=" * 65)
        print(f"       INDUSTRIAL PREDICTIVE MAINTENANCE BENCHMARK: {model_name.upper()}")
        print("=" * 65)
        print(" [RUL Regression Metrics]")
        print(f"  • Root Mean Squared Error (RMSE): {rul_metrics['RMSE_cycles']} cycles")
        print(f"  • Mean Absolute Error (MAE):     {rul_metrics['MAE_cycles']} cycles")
        print(f"  • Coefficient of Determination:  {rul_metrics['R2_Score'] * 100:.2f}% (R²)")
        print(f"  • Mean Abs Percentage Error:     {rul_metrics['MAPE_pct']}%")
        print(f"  • NASA PHM Asymmetric Score:     {rul_metrics['NASA_PHM_Score']}")
        print("-" * 65)
        print(" [Fault Mode Classification Metrics]")
        print(f"  • Multi-class Accuracy:          {fault_metrics['Accuracy'] * 100:.2f}%")
        print(f"  • Weighted F1-Score:             {fault_metrics['F1_Weighted'] * 100:.2f}%")
        print(f"  • Weighted Precision:            {fault_metrics['Precision_Weighted'] * 100:.2f}%")
        print(f"  • Weighted Recall:               {fault_metrics['Recall_Weighted'] * 100:.2f}%")
        print("=" * 65 + "\n")
