"""
Industrial Machinery Telemetry & Degradation Dataset Generator.
Simulates realistic multi-sensor telemetry for heavy rotating machinery (turbofans, CNC spindles, bearings)
with true non-linear degradation profiles, operating regimes, and distinct failure modes.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional


class IndustrialMachinerySimulator:
    """
    Simulates multi-unit fleet telemetry under degradation paths inspired by NASA C-MAPSS
    and IEEE PHM Bearing benchmark datasets.
    """

    FAULT_MODES = {
        0: "Healthy",
        1: "Bearing_Inner_Race_Fault",
        2: "Thermal_Lubrication_Breakdown",
        3: "Hydraulic_Cavitation_Fault"
    }

    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.seed = seed

    def generate_fleet_telemetry(
        self,
        num_machines: int = 60,
        min_cycles: int = 120,
        max_cycles: int = 350,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Generates fleet-wide multi-cycle sensor telemetry across all machine units.
        """
        all_records = []

        for unit_id in range(1, num_machines + 1):
            total_lifespan = np.random.randint(min_cycles, max_cycles + 1)
            fault_type = np.random.choice([1, 2, 3], p=[0.45, 0.35, 0.20])
            
            # Baseline machine characteristics
            base_rpm = np.random.normal(3000, 50)
            base_temp = np.random.normal(55, 3.0)
            base_pressure = np.random.normal(120, 4.0)
            base_current = np.random.normal(18.5, 0.8)
            base_vib_x = np.random.normal(0.45, 0.05)
            base_vib_y = np.random.normal(0.42, 0.05)
            base_acoustic = np.random.normal(35.0, 2.0)

            # Degradation onset cycle (point where micro-wear begins)
            degradation_start = int(total_lifespan * np.random.uniform(0.40, 0.65))

            for cycle in range(1, total_lifespan + 1):
                rul = total_lifespan - cycle
                degradation_progress = 0.0
                
                if cycle > degradation_start:
                    normalized_deg = (cycle - degradation_start) / (total_lifespan - degradation_start)
                    # Non-linear exponential wear curve
                    degradation_progress = np.power(normalized_deg, np.random.uniform(1.8, 2.5))

                # Operating load variations (e.g. cycle fluctuations)
                load_factor = 1.0 + 0.15 * np.sin(2 * np.pi * cycle / 40.0)
                noise = np.random.normal(0, 1.0, size=7)

                # Sensor modeling based on active fault mechanics
                if fault_type == 1: # Bearing Fault (dominant in vibration and acoustic)
                    vib_x = base_vib_x + (degradation_progress * 4.2) + (noise[0] * 0.08 * (1 + degradation_progress * 2))
                    vib_y = base_vib_y + (degradation_progress * 3.8) + (noise[1] * 0.07 * (1 + degradation_progress * 2))
                    acoustic = base_acoustic + (degradation_progress * 45.0) + noise[2] * 1.5
                    temp = base_temp + (degradation_progress * 18.0) * load_factor + noise[3] * 0.8
                    current = base_current + (degradation_progress * 4.0) * load_factor + noise[4] * 0.3
                    pressure = base_pressure - (degradation_progress * 6.0) + noise[5] * 0.9
                    rpm = base_rpm - (degradation_progress * 45.0) + noise[6] * 12.0

                elif fault_type == 2: # Thermal/Lubrication (dominant in temp and current friction)
                    temp = base_temp + (degradation_progress * 48.0) * load_factor + noise[3] * 1.2
                    current = base_current + (degradation_progress * 9.5) * load_factor + noise[4] * 0.4
                    vib_x = base_vib_x + (degradation_progress * 1.8) + noise[0] * 0.06
                    vib_y = base_vib_y + (degradation_progress * 1.6) + noise[1] * 0.06
                    acoustic = base_acoustic + (degradation_progress * 22.0) + noise[2] * 1.0
                    pressure = base_pressure - (degradation_progress * 12.0) + noise[5] * 1.1
                    rpm = base_rpm - (degradation_progress * 70.0) + noise[6] * 15.0

                else: # Hydraulic Cavitation (dominant in pressure drop and oscillation)
                    pressure = base_pressure - (degradation_progress * 42.0) + (noise[5] * 2.5 * (1 + degradation_progress * 3))
                    vib_x = base_vib_x + (degradation_progress * 2.4) + noise[0] * 0.1
                    vib_y = base_vib_y + (degradation_progress * 2.6) + noise[1] * 0.1
                    acoustic = base_acoustic + (degradation_progress * 30.0) + noise[2] * 1.8
                    temp = base_temp + (degradation_progress * 22.0) + noise[3] * 0.9
                    current = base_current + (degradation_progress * 5.2) + noise[4] * 0.4
                    rpm = base_rpm - (degradation_progress * 95.0) + noise[6] * 20.0

                # Target annotations
                is_failed_soon = 1 if rul <= 30 else 0
                active_mode = fault_type if cycle > degradation_start else 0

                all_records.append({
                    "unit_id": unit_id,
                    "cycle": cycle,
                    "rotational_speed_rpm": round(float(rpm), 2),
                    "vibration_x_g": round(float(vib_x), 4),
                    "vibration_y_g": round(float(vib_y), 4),
                    "temperature_c": round(float(temp), 2),
                    "hydraulic_pressure_bar": round(float(pressure), 2),
                    "motor_current_a": round(float(current), 2),
                    "acoustic_emission_db": round(float(acoustic), 2),
                    "degradation_index": round(float(degradation_progress), 4),
                    "rul": int(rul),
                    "failure_imminent": int(is_failed_soon),
                    "fault_mode": int(active_mode),
                    "fault_label": self.FAULT_MODES[active_mode]
                })

        df = pd.DataFrame(all_records)

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False)
            print(f"[Dataset Generator] Successfully generated {len(df):,} records for {num_machines} machines at: {save_path}")

        return df


def generate_default_dataset(output_path: str = "data/raw_sensor_telemetry.csv") -> pd.DataFrame:
    """Helper entrypoint for rapid generation."""
    sim = IndustrialMachinerySimulator(seed=42)
    return sim.generate_fleet_telemetry(num_machines=60, save_path=output_path)


if __name__ == "__main__":
    generate_default_dataset()
