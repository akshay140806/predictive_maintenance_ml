"""
Unit and Integration Tests for Industrial Predictive Maintenance ML Pipeline.
"""

import os
import pytest
import numpy as np
import pandas as pd

from src.dataset_generator import IndustrialMachinerySimulator
from src.feature_engineering import IndustrialFeatureExtractor
from src.models import PredictiveMaintenanceModelSuite
from src.evaluator import IndustrialEvaluator


@pytest.fixture
def sample_telemetry():
    sim = IndustrialMachinerySimulator(seed=123)
    return sim.generate_fleet_telemetry(num_machines=5, min_cycles=20, max_cycles=35)


def test_dataset_generator(sample_telemetry):
    assert isinstance(sample_telemetry, pd.DataFrame)
    assert len(sample_telemetry) > 0
    assert sample_telemetry["unit_id"].nunique() == 5
    
    expected_cols = [
        "unit_id", "cycle", "rotational_speed_rpm", "vibration_x_g",
        "vibration_y_g", "temperature_c", "hydraulic_pressure_bar",
        "motor_current_a", "acoustic_emission_db", "rul", "failure_imminent", "fault_mode"
    ]
    for col in expected_cols:
        assert col in sample_telemetry.columns
    assert sample_telemetry.isna().sum().sum() == 0


def test_feature_extractor(sample_telemetry):
    extractor = IndustrialFeatureExtractor(rolling_windows=[3])
    df_feat, feature_names = extractor.fit_transform(sample_telemetry)

    assert len(feature_names) > 10
    assert "vibration_magnitude_g" in df_feat.columns
    assert "thermal_current_ratio" in df_feat.columns
    assert df_feat[feature_names].isna().sum().sum() == 0


def test_model_training_and_evaluation(sample_telemetry):
    extractor = IndustrialFeatureExtractor(rolling_windows=[3])
    df_feat, feature_names = extractor.fit_transform(sample_telemetry)

    X = df_feat[feature_names]
    y_rul = df_feat["rul"]
    y_fault = df_feat["fault_mode"]

    # Test RUL model
    rul_model = PredictiveMaintenanceModelSuite.get_rul_regressor("random_forest", {"n_estimators": 10})
    rul_model.fit(X, y_rul)
    preds = rul_model.predict(X)
    assert len(preds) == len(y_rul)

    metrics = IndustrialEvaluator.evaluate_rul_regression(y_rul.values, preds)
    assert "RMSE_cycles" in metrics
    assert metrics["RMSE_cycles"] >= 0

    # Test Fault Classifier
    fault_model = PredictiveMaintenanceModelSuite.get_fault_classifier("random_forest", {"n_estimators": 10})
    fault_model.fit(X, y_fault)
    f_preds = fault_model.predict(X)
    f_metrics = IndustrialEvaluator.evaluate_fault_classification(y_fault.values, f_preds)
    assert "Accuracy" in f_metrics
    assert 0.0 <= f_metrics["Accuracy"] <= 1.0


def test_asymmetric_phm_score():
    y_true = np.array([50, 30, 20])
    y_pred_early = np.array([45, 25, 15])  # early predictions
    y_pred_late = np.array([55, 35, 25])   # late predictions

    score_early = IndustrialEvaluator.phm_asymmetric_score(y_true, y_pred_early)
    score_late = IndustrialEvaluator.phm_asymmetric_score(y_true, y_pred_late)

    # Late predictions carry a heavier exponential penalty than early
    assert score_late > score_early
