"""
Industrial Predictive Maintenance & RUL Training Orchestrator.
Executes dataset ingestion/simulation, feature engineering, Optuna hyperparameter optimization,
multi-task model fitting, and validation benchmarks.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import GroupKFold

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.dataset_generator import IndustrialMachinerySimulator
from src.feature_engineering import IndustrialFeatureExtractor
from src.models import PredictiveMaintenanceModelSuite
from src.evaluator import IndustrialEvaluator
from src.onnx_exporter import ProductionExporter

# Silence Optuna logging noise
optuna.logging.set_verbosity(optuna.logging.WARNING)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Industrial Machinery Predictive Maintenance Models.")
    parser.add_argument("--model", type=str, default="xgboost", choices=["xgboost", "lightgbm", "random_forest"],
                        help="Model algorithm to train.")
    parser.add_argument("--generate-data", action="store_true", default=True,
                        help="Simulate synthetic industrial machinery telemetry.")
    parser.add_argument("--data-path", type=str, default="data/raw_sensor_telemetry.csv",
                        help="Path to raw telemetry CSV.")
    parser.add_argument("--tune", action="store_true",
                        help="Run Optuna hyperparameter tuning.")
    parser.add_argument("--n-trials", type=int, default=15,
                        help="Number of Optuna tuning trials.")
    parser.add_argument("--output-dir", type=str, default="models",
                        help="Directory to save trained models.")
    return parser.parse_args()


def tune_xgboost(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_trials: int = 15) -> dict:
    """Uses Optuna to find optimal hyperparameters under GroupKFold CV."""
    print(f"\n[HPO] Starting Optuna Hyperparameter Optimization ({n_trials} trials)...")
    
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
            "random_state": 42,
            "n_jobs": -1
        }
        
        gkf = GroupKFold(n_splits=3)
        scores = []
        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
            
            model = PredictiveMaintenanceModelSuite.get_rul_regressor("xgboost", params)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_va)
            rmse = np.sqrt(np.mean((y_va - preds) ** 2))
            scores.append(rmse)
            
        return np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    print(f"[HPO] Best Trial RMSE: {study.best_value:.3f} cycles")
    print(f"[HPO] Best Hyperparameters: {study.best_params}")
    return study.best_params


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.data_path) or ".", exist_ok=True)

    # 1. Dataset Generation or Ingestion
    if args.generate_data or not os.path.exists(args.data_path):
        print("[Pipeline] Generating industrial fleet degradation telemetry dataset...")
        sim = IndustrialMachinerySimulator(seed=42)
        raw_df = sim.generate_fleet_telemetry(num_machines=70, save_path=args.data_path)
    else:
        print(f"[Pipeline] Loading existing telemetry from {args.data_path}...")
        raw_df = pd.read_csv(args.data_path)

    print(f"[Pipeline] Telemetry shape: {raw_df.shape} | Unique Machines: {raw_df['unit_id'].nunique()}")

    # 2. Feature Engineering
    print("[Pipeline] Running feature extraction & rolling degradation transformations...")
    extractor = IndustrialFeatureExtractor(rolling_windows=[5, 15])
    df_feat, feature_names = extractor.fit_transform(raw_df)
    print(f"[Pipeline] Extracted {len(feature_names)} features.")

    # 3. Train / Test Split by Machine Unit ID (Prevents temporal data leakage)
    unique_units = df_feat["unit_id"].unique()
    np.random.seed(42)
    test_units = np.random.choice(unique_units, size=int(len(unique_units) * 0.20), replace=False)
    train_mask = ~df_feat["unit_id"].isin(test_units)
    test_mask = df_feat["unit_id"].isin(test_units)

    X_train = df_feat.loc[train_mask, feature_names]
    y_train_rul = df_feat.loc[train_mask, "rul"]
    y_train_fault = df_feat.loc[train_mask, "fault_mode"]
    groups_train = df_feat.loc[train_mask, "unit_id"]

    X_test = df_feat.loc[test_mask, feature_names]
    y_test_rul = df_feat.loc[test_mask, "rul"]
    y_test_fault = df_feat.loc[test_mask, "fault_mode"]

    print(f"[Pipeline] Train Set: {X_train.shape[0]} rows ({len(unique_units) - len(test_units)} units) | "
          f"Test Set: {X_test.shape[0]} rows ({len(test_units)} units)")

    # 4. Optional Hyperparameter Tuning
    best_params = {}
    if args.tune and args.model == "xgboost":
        best_params = tune_xgboost(X_train, y_train_rul, groups_train, n_trials=args.n_trials)

    # 5. Model Training (RUL Regression + Fault Classification)
    print(f"\n[Training] Fitting RUL Regressor ({args.model.upper()})...")
    rul_model = PredictiveMaintenanceModelSuite.get_rul_regressor(args.model, best_params)
    rul_model.fit(X_train, y_train_rul)

    print(f"[Training] Fitting Fault Mode Classifier ({args.model.upper()})...")
    fault_model = PredictiveMaintenanceModelSuite.get_fault_classifier(args.model)
    fault_model.fit(X_train, y_train_fault)

    # 6. Evaluation
    print("\n[Evaluation] Generating validation metrics on unseen industrial machines...")
    rul_preds = rul_model.predict(X_test)
    fault_preds = fault_model.predict(X_test)

    rul_metrics = IndustrialEvaluator.evaluate_rul_regression(y_test_rul.values, rul_preds)
    fault_metrics = IndustrialEvaluator.evaluate_fault_classification(y_test_fault.values, fault_preds)

    IndustrialEvaluator.print_benchmark_table(args.model, rul_metrics, fault_metrics)

    # 7. Model Serialization & Export
    model_payload = {
        "rul_model": rul_model,
        "fault_model": fault_model,
        "feature_names": feature_names,
        "extractor": extractor,
        "metadata": {
            "model_type": args.model,
            "rul_metrics": rul_metrics,
            "fault_metrics": {k: v for k, v in fault_metrics.items() if k != "Report"},
            "num_features": len(feature_names),
            "train_machines": int(len(unique_units) - len(test_units)),
            "test_machines": int(len(test_units))
        }
    }

    model_save_path = os.path.join(args.output_dir, "predictive_maintenance_pipeline.joblib")
    PredictiveMaintenanceModelSuite.save_pipeline(
        model_obj=model_payload,
        feature_names=feature_names,
        metadata=model_payload["metadata"],
        filepath=model_save_path
    )

    # Export production bundle
    ProductionExporter.export_inference_bundle(model_payload, output_dir=os.path.join(args.output_dir, "production_bundle"))
    print("\n[Complete] Pipeline finished successfully! Model is ready for deployment and evaluation.")


if __name__ == "__main__":
    main()
