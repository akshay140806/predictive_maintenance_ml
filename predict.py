"""
Production Inference and Machine Health Scoring CLI.
Accepts live or batch sensor telemetry inputs and returns RUL estimates,
health states, and failure mode diagnostics.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# Configure UTF-8 for cross-platform console output
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.models import PredictiveMaintenanceModelSuite
from src.dataset_generator import IndustrialMachinerySimulator


def parse_args():
    parser = argparse.ArgumentParser(description="Run Inference on Industrial Machine Telemetry.")
    parser.add_argument("--model-path", type=str, default="models/predictive_maintenance_pipeline.joblib",
                        help="Path to trained model pipeline.")
    parser.add_argument("--rpm", type=float, default=2950.0, help="Spindle RPM")
    parser.add_argument("--vib-x", type=float, default=1.85, help="Vibration X (g)")
    parser.add_argument("--vib-y", type=float, default=1.72, help="Vibration Y (g)")
    parser.add_argument("--temp", type=float, default=74.5, help="Temperature (°C)")
    parser.add_argument("--pressure", type=float, default=112.0, help="Hydraulic Pressure (bar)")
    parser.add_argument("--current", type=float, default=21.4, help="Motor Current (A)")
    parser.add_argument("--acoustic", type=float, default=62.0, help="Acoustic Emission (dB)")
    parser.add_argument("--batch-file", type=str, default=None, help="Optional CSV file for batch inference.")
    return parser.parse_args()


def get_health_status(rul: float) -> str:
    if rul > 60:
        return "🟢 HEALTHY / NOMINAL"
    elif rul > 25:
        return "🟡 WARNING / INSPECTION RECOMMENDED"
    else:
        return "🔴 CRITICAL / IMMINENT FAILURE HAZARD"


def main():
    args = parse_args()

    if not os.path.exists(args.model_path):
        print(f"[Error] Model artifact '{args.model_path}' not found. Run 'python train.py' first.")
        return

    pipeline_data = PredictiveMaintenanceModelSuite.load_pipeline(args.model_path)
    model_obj = pipeline_data["model"]
    rul_model = model_obj["rul_model"]
    fault_model = model_obj["fault_model"]
    extractor = model_obj["extractor"]
    feature_names = model_obj["feature_names"]

    if args.batch_file:
        print(f"[Inference] Processing batch file: {args.batch_file}")
        batch_df = pd.read_csv(args.batch_file)
        feat_df = extractor.transform(batch_df)
        X = feat_df[feature_names]
        
        ruls = rul_model.predict(X)
        fault_classes = fault_model.predict(X)
        
        batch_df["predicted_rul"] = np.round(ruls, 1)
        batch_df["predicted_fault_mode"] = [IndustrialMachinerySimulator.FAULT_MODES.get(c, "Unknown") for c in fault_classes]
        batch_df["health_status"] = [get_health_status(r) for r in ruls]
        
        out_path = "batch_predictions_output.csv"
        batch_df.to_csv(out_path, index=False)
        print(f"[Inference] Batch predictions saved to {out_path}")
        return

    # Single-sample inference simulation
    sample_df = pd.DataFrame([{
        "unit_id": 1,
        "cycle": 1,
        "rotational_speed_rpm": args.rpm,
        "vibration_x_g": args.vib_x,
        "vibration_y_g": args.vib_y,
        "temperature_c": args.temp,
        "hydraulic_pressure_bar": args.pressure,
        "motor_current_a": args.current,
        "acoustic_emission_db": args.acoustic,
    }])

    feat_df = extractor.transform(sample_df)
    X = feat_df[feature_names]

    predicted_rul = float(rul_model.predict(X)[0])
    predicted_fault_idx = int(fault_model.predict(X)[0])
    fault_label = IndustrialMachinerySimulator.FAULT_MODES.get(predicted_fault_idx, "Unknown")
    status = get_health_status(predicted_rul)

    print("\n" + "=" * 55)
    print("      FACTORY MACHINERY REAL-TIME DIAGNOSTIC")
    print("=" * 55)
    print(f"  • Input Telemetry: {args.rpm} RPM | {args.vib_x}g Vib | {args.temp}°C | {args.pressure} bar")
    print("-" * 55)
    print(f"  • Predicted Remaining Life (RUL): {predicted_rul:.1f} Operating Cycles")
    print(f"  • Equipment Health Status:        {status}")
    print(f"  • Diagnostic Fault Pattern:       {fault_label}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
