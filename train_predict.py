#!/usr/bin/env python3
"""Train and evaluate one-minute-ahead orbital telemetry forecasts.

The script uses a chronological holdout to avoid training on future samples.
It forecasts battery state of charge and node temperature and compares each
forecast against a persistence baseline (the current value carried forward).
Run with ``python src/train_predict.py`` from the ``leo_orch`` project folder.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

if __package__:
    from .telemetry_features import (
        FEATURE_COLUMNS,
        TARGET_COLUMNS,
        build_next_step_features,
    )
else:
    from telemetry_features import (
        FEATURE_COLUMNS,
        TARGET_COLUMNS,
        build_next_step_features,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "orbital_telemetry.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

REQUIRED_COLUMNS = [
    "minute",
    "timestamp_label",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]
FORECAST_HORIZON_MINUTES = 1
TRAIN_FRACTION = 0.8
RANDOM_SEED = 42


def load_dataset(path):
    """Load and validate the source telemetry before feature construction."""
    if not path.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {path}")

    frame = pd.read_csv(path)
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            "Telemetry CSV columns do not match the expected schema: "
            f"{list(frame.columns)}"
        )
    if len(frame) < 10:
        raise ValueError("At least 10 telemetry rows are required.")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Telemetry CSV contains missing values.")
    if not np.isfinite(frame.select_dtypes(include=np.number).to_numpy()).all():
        raise ValueError("Telemetry CSV contains non-finite numeric values.")
    if not frame["minute"].is_monotonic_increasing or frame["minute"].duplicated().any():
        raise ValueError("Minute values must be strictly increasing and unique.")
    if not frame["minute"].diff().dropna().eq(1).all():
        raise ValueError("Training telemetry must have one-minute intervals.")
    if not frame["timestamp_label"].is_unique:
        raise ValueError("Timestamp labels must be unique.")

    return frame


def prepare_features_and_targets(frame):
    """Pair each minute's observed features with the following minute's targets."""
    current_rows = frame.iloc[:-FORECAST_HORIZON_MINUTES]
    features = build_next_step_features(current_rows)

    current_targets = current_rows[TARGET_COLUMNS].reset_index(drop=True)
    future_targets = frame.iloc[FORECAST_HORIZON_MINUTES:][
        TARGET_COLUMNS
    ].reset_index(drop=True)
    target_deltas = future_targets - current_targets
    prediction_timestamps = frame.iloc[FORECAST_HORIZON_MINUTES:][
        ["minute", "timestamp_label"]
    ].reset_index(drop=True)
    return features, current_targets, target_deltas, future_targets, prediction_timestamps


def evaluate_regressor(actual, predicted):
    """Return standard regression metrics for each forecast target."""
    results = {}
    for column in TARGET_COLUMNS:
        results[column] = {
            "mae": float(mean_absolute_error(actual[column], predicted[column])),
            "rmse": float(
                np.sqrt(mean_squared_error(actual[column], predicted[column]))
            ),
        }
    return results


def train_and_evaluate(frame):
    """Fit on the earlier samples and evaluate on the later chronological holdout."""
    (
        features,
        current_targets,
        target_deltas,
        future_targets,
        prediction_timestamps,
    ) = prepare_features_and_targets(frame)
    split_index = int(len(features) * TRAIN_FRACTION)
    if split_index < 2 or split_index >= len(features):
        raise ValueError("Not enough rows for a chronological train/test split.")

    train_features = features.iloc[:split_index]
    test_features = features.iloc[split_index:]
    train_deltas = target_deltas.iloc[:split_index]
    test_targets = future_targets.iloc[split_index:].reset_index(drop=True)
    current_test_targets = current_targets.iloc[split_index:].reset_index(drop=True)
    test_timestamps = prediction_timestamps.iloc[split_index:]

    model = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(train_features, train_deltas)
    predicted_deltas = pd.DataFrame(
        model.predict(test_features), columns=TARGET_COLUMNS
    )
    model_predictions = current_test_targets + predicted_deltas
    persistence_predictions = current_test_targets
    actual_targets = test_targets

    predictions = test_timestamps.reset_index(drop=True).copy()
    for target in TARGET_COLUMNS:
        predictions[f"{target}_actual"] = actual_targets[target]
        predictions[f"{target}_predicted"] = model_predictions[target]
        predictions[f"{target}_persistence"] = persistence_predictions[target]

    metrics = {
        "forecast_horizon_minutes": FORECAST_HORIZON_MINUTES,
        "train_rows": len(train_features),
        "test_rows": len(test_features),
        "train_fraction": TRAIN_FRACTION,
        "model": evaluate_regressor(actual_targets, model_predictions),
        "persistence_baseline": evaluate_regressor(
            actual_targets, persistence_predictions
        ),
    }
    return model, predictions, metrics, len(train_features)


def save_outputs(model, predictions, metrics, training_rows):
    """Write the trained model, test forecasts, and evaluation metrics."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "telemetry_model.joblib"
    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    metrics_path = OUTPUT_DIR / "metrics.json"

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "forecast_horizon_minutes": FORECAST_HORIZON_MINUTES,
            "prediction_mode": "current state plus predicted next-minute delta",
            "training_rows": training_rows,
        },
        model_path,
    )
    predictions.to_csv(predictions_path, index=False)
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")

    return model_path, predictions_path, metrics_path


def main():
    telemetry = load_dataset(DATA_PATH)
    model, predictions, metrics, training_rows = train_and_evaluate(telemetry)
    paths = save_outputs(model, predictions, metrics, training_rows)

    print(
        f"Forecast horizon: {FORECAST_HORIZON_MINUTES} minute(s); "
        f"train rows: {metrics['train_rows']}; test rows: {metrics['test_rows']}"
    )
    for baseline_name in ("model", "persistence_baseline"):
        print(f"{baseline_name}:")
        for target, scores in metrics[baseline_name].items():
            print(f"  {target}: MAE={scores['mae']:.5f}, RMSE={scores['rmse']:.5f}")
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
