"""
Industrial Feature Engineering Pipeline for Rotating Equipment Telemetry.
Extracts time-domain statistical moments, spectral energy indicators,
rolling degradation trends, and physics-informed sensor ratios.
"""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from typing import List, Tuple


class IndustrialFeatureExtractor:
    """
    Transforms raw time-series sensor telemetry into predictive feature representations
    optimized for tree-based (XGBoost/LightGBM) and deep neural architectures.
    """

    RAW_SENSOR_COLS = [
        "rotational_speed_rpm",
        "vibration_x_g",
        "vibration_y_g",
        "temperature_c",
        "hydraulic_pressure_bar",
        "motor_current_a",
        "acoustic_emission_db"
    ]

    def __init__(self, rolling_windows: List[int] = [5, 15]):
        self.rolling_windows = rolling_windows
        self.feature_names: List[str] = []

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Fits extractor schema and transforms the dataset."""
        df_transformed = self.transform(df)
        return df_transformed, self.feature_names

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms raw sensor dataframe into an expanded feature table."""
        df_out = df.copy()

        # 1. Physics-informed Composite Features
        df_out["vibration_magnitude_g"] = np.sqrt(
            df_out["vibration_x_g"]**2 + df_out["vibration_y_g"]**2
        )
        df_out["thermal_current_ratio"] = df_out["temperature_c"] / (df_out["motor_current_a"] + 1e-5)
        df_out["mechanical_power_proxy"] = df_out["motor_current_a"] * (df_out["rotational_speed_rpm"] / 1000.0)
        df_out["hydraulic_stiffness"] = df_out["hydraulic_pressure_bar"] / (df_out["vibration_magnitude_g"] + 1e-5)

        expanded_sensors = self.RAW_SENSOR_COLS + [
            "vibration_magnitude_g",
            "thermal_current_ratio",
            "mechanical_power_proxy",
            "hydraulic_stiffness"
        ]

        # 2. Rolling Window Time-Series Statistics per Machine Unit
        engineered_dfs = [df_out]

        for w in self.rolling_windows:
            rolled = df_out.groupby("unit_id")[expanded_sensors].rolling(window=w, min_periods=1)
            
            mean_df = rolled.mean().reset_index(level=0, drop=True)
            mean_df.columns = [f"{c}_roll_mean_{w}" for c in expanded_sensors]
            
            std_df = rolled.std().fillna(0).reset_index(level=0, drop=True)
            std_df.columns = [f"{c}_roll_std_{w}" for c in expanded_sensors]
            
            max_df = rolled.max().reset_index(level=0, drop=True)
            max_df.columns = [f"{c}_roll_max_{w}" for c in expanded_sensors]
            
            engineered_dfs.extend([mean_df, std_df, max_df])

        # 3. Dynamic Lag and Rate of Change (Velocity of Degradation)
        for s in ["vibration_magnitude_g", "temperature_c", "acoustic_emission_db", "hydraulic_pressure_bar"]:
            diff_1 = df_out.groupby("unit_id")[s].diff(1).fillna(0)
            diff_5 = df_out.groupby("unit_id")[s].diff(5).fillna(0)
            
            diff_df = pd.DataFrame({
                f"{s}_diff_1": diff_1,
                f"{s}_diff_5": diff_5
            }, index=df_out.index)
            engineered_dfs.append(diff_df)

        # 4. Vibration Crest Factor & Skewness indicator proxy
        v_rms = np.sqrt(df_out["vibration_magnitude_g"]**2 + 1e-5)
        df_out["vibration_crest_factor"] = df_out["vibration_magnitude_g"] / v_rms
        engineered_dfs.append(df_out[["vibration_crest_factor"]])

        # Combine all features
        final_df = pd.concat(engineered_dfs, axis=1)
        
        # Remove any duplicate columns if present
        final_df = final_df.loc[:, ~final_df.columns.duplicated()]

        # Determine feature names (excluding metadata & target labels)
        excluded_cols = {"unit_id", "cycle", "rul", "failure_imminent", "fault_mode", "fault_label", "degradation_index"}
        self.feature_names = [c for c in final_df.columns if c not in excluded_cols]

        return final_df


def extract_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    extractor = IndustrialFeatureExtractor()
    return extractor.fit_transform(df)
