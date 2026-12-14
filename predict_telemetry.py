#!/usr/bin/env python3
"""Load the trained model bundle and forecast the next telemetry minute.

Run ``python src/predict_telemetry.py`` from the ``leo_orch`` directory to
forecast the next minute for every row in the telemetry CSV.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "orbital_telemetry.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "telemetry_model.joblib"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "next_minute_predictions.csv"

REQUIRED_COLUMNS = [
    "minute",
    "timestamp_label",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]


def load_telemetry(path):
    """Load one or more current telemetry rows and validate their shape."""
    if not path.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {path}")

    frame = pd.read_csv(path)
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            "Telemetry CSV columns do not match the expected schema: "
            f"{list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("Telemetry CSV must contain at least one row.")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Telemetry CSV contains missing values.")
    numeric_values = frame.select_dtypes(include=np.number).to_numpy()
    if not np.isfinite(numeric_values).all():
        raise ValueError("Telemetry CSV contains non-finite numeric values.")
    if not frame["timestamp_label"].astype(str).str.strip().ne("").all():
        raise ValueError("Telemetry CSV contains an empty timestamp label.")

    return frame


def load_model_bundle(path):
    """Load the estimator bundle and verify its prediction metadata."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {path}. Run src/train_predict.py first."
        )
    bundle = joblib.load(path)
    expected_metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "forecast_horizon_minutes": 1,
    }
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Unsupported model artifact format: {path}")
    for key, expected_value in expected_metadata.items():
        if bundle.get(key) != expected_value:
            raise ValueError(
                f"Model artifact has incompatible {key}; retrain it with "
                "src/train_predict.py."
            )
    return bundle


def predict_next_minute(telemetry, bundle):
    """Return one-minute-ahead SOC and temperature forecasts for each row."""
    features = build_next_step_features(telemetry)
    model_features = features[bundle["feature_columns"]]
    predicted_deltas = np.asarray(bundle["model"].predict(model_features))
    expected_shape = (len(telemetry), len(TARGET_COLUMNS))
    if predicted_deltas.shape != expected_shape:
        raise ValueError(
            f"Model returned shape {predicted_deltas.shape}; expected {expected_shape}."
        )
    if not np.isfinite(predicted_deltas).all():
        raise ValueError("Model returned a non-finite forecast.")

    predictions = pd.DataFrame(
        telemetry[["minute"]].to_numpy() + 1,
        columns=["minute"],
    )
    timestamps = pd.to_datetime(
        telemetry["timestamp_label"], utc=True, errors="raise"
    ) + pd.Timedelta(minutes=1)
    predictions["timestamp_label"] = timestamps.dt.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    ).to_numpy()

    for index, target in enumerate(TARGET_COLUMNS):
        forecasts = telemetry[target].to_numpy() + predicted_deltas[:, index]
        if target == "battery_soc":
            forecasts = np.clip(forecasts, 5.0, 100.0)
        else:
            forecasts = np.clip(forecasts, 0.0, 90.0)
        predictions[f"{target}_predicted"] = forecasts

    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    telemetry = load_telemetry(args.input_csv)
    bundle = load_model_bundle(args.model)
    predictions = predict_next_minute(telemetry, bundle)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_csv, index=False)
    print(f"Generated {len(predictions)} next-minute forecasts.")
    print(f"Saved predictions to {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()
