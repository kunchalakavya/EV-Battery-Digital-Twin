
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from functools import lru_cache
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_PATH = os.environ.get("BATTERY_PROJECT_PATH", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
MODEL_PATH = os.path.join(PROJECT_PATH, "saved_models")
PROCESSED_PATH = os.path.join(PROJECT_PATH, "data", "processed")

SOC_FEATURES = [
    "voltage", "current", "temperature", "ambient_temperature"
]

SOH_FEATURES = [
    "voltage_mean", "voltage_min", "voltage_max",
    "current_mean", "temperature_mean", "temperature_max",
    "discharge_duration"
]

WINDOW_SIZE = 50


@lru_cache(maxsize=4)
def load_model(model_name):
    path = os.path.join(MODEL_PATH, model_name)
    return tf.keras.models.load_model(path, compile=False)


@lru_cache(maxsize=4)
def load_scaler(scaler_name):
    path = os.path.join(PROCESSED_PATH, scaler_name)
    return joblib.load(path)


def predict_nasa_soc(battery_df):
    model = load_model("GRU_SoC.keras")
    scaler_X = load_scaler("scaler_X.pkl")
    scaler_soc = load_scaler("scaler_soc.pkl")

    results = []

    for (battery_id, cycle_number), group in battery_df.groupby(
        ["battery_id", "cycle_number"]
    ):
        group = group.sort_values("time").reset_index(drop=True)

        if len(group) <= WINDOW_SIZE:
            continue

        features = scaler_X.transform(group[SOC_FEATURES])

        windows = np.array([
            features[i:i + WINDOW_SIZE]
            for i in range(len(features) - WINDOW_SIZE)
        ])

        predictions_scaled = model.predict(windows, verbose=0).reshape(-1, 1)
        predictions = scaler_soc.inverse_transform(
            predictions_scaled
        ).flatten()

        for i, prediction in enumerate(predictions):
            target_row = group.iloc[i + WINDOW_SIZE]

            results.append({
                "battery_id": battery_id,
                "cycle_number": cycle_number,
                "time": target_row["time"],
                "Actual SoC": target_row["SoC"],
                "Predicted SoC": prediction
            })

    return pd.DataFrame(results)


def predict_nasa_soh_transformer(battery_df):
    """Legacy neural Transformer prediction, retained for reference only."""
    model = load_model("Transformer_SoH.keras")
    scaler_X = load_scaler("scaler_cycle_X.pkl")
    scaler_soh = load_scaler("scaler_cycle_soh.pkl")

    cycle_data = battery_df.groupby(
        ["battery_id", "cycle_number"]
    ).agg(
        voltage_mean=("voltage", "mean"),
        voltage_min=("voltage", "min"),
        voltage_max=("voltage", "max"),
        current_mean=("current", "mean"),
        temperature_mean=("temperature", "mean"),
        temperature_max=("temperature", "max"),
        discharge_duration=("time", "max"),
        Actual_SoH=("SoH", "first")
    ).reset_index()

    features = scaler_X.transform(cycle_data[SOH_FEATURES])
    sequence_features = features.reshape(-1, 1, len(SOH_FEATURES))
    predictions_scaled = model.predict(sequence_features, verbose=0).reshape(-1, 1)

    cycle_data["Predicted SoH"] = scaler_soh.inverse_transform(
        predictions_scaled
    ).flatten()
    cycle_data.rename(columns={"Actual_SoH": "Actual SoH"}, inplace=True)
    return cycle_data


# The new cycle-level Extra Trees model is stored separately from the original
# neural models. Support both common Colab Drive mount points because the
# training notebook and the existing dashboard may use different mount paths.
NASA_SOH_LOBO_MODEL_DIRS = [
    os.path.join(MODEL_PATH, "NASA_SoH_LOBO"),
]
NASA_SOH_LOBO_MODEL_FILENAME = "ExtraTrees_SoH.joblib"
NASA_SOH_LOBO_FEATURE_FILENAME = "feature_names.joblib"
NASA_SOH_LOBO_FEATURES = [
    "voltage_mean", "voltage_min", "voltage_max",
    "current_mean", "temperature_mean", "temperature_max",
    "duration", "ambient_mean", "cycle_number",
    "voltage_std", "current_std", "temperature_std",
]


@lru_cache(maxsize=1)
def load_nasa_soh_lobo_assets():
    """Load the newest available B0025-held-out Extra Trees model and feature order."""
    valid_dirs = []
    for model_dir in NASA_SOH_LOBO_MODEL_DIRS:
        model_path = os.path.join(model_dir, NASA_SOH_LOBO_MODEL_FILENAME)
        feature_path = os.path.join(model_dir, NASA_SOH_LOBO_FEATURE_FILENAME)
        if os.path.isfile(model_path) and os.path.isfile(feature_path):
            # If both Colab mount points exist, use the most recently saved model.
            valid_dirs.append((os.path.getmtime(model_path), model_path, feature_path))

    if not valid_dirs:
        raise FileNotFoundError(
            "NASA SoH Extra Trees files were not found. Expected "
            f"{NASA_SOH_LOBO_MODEL_FILENAME} and {NASA_SOH_LOBO_FEATURE_FILENAME} "
            "inside one of these folders: " + "; ".join(NASA_SOH_LOBO_MODEL_DIRS)
        )

    _, model_path, feature_path = max(valid_dirs, key=lambda item: item[0])
    model = joblib.load(model_path)
    feature_names = list(joblib.load(feature_path))
    if not feature_names:
        raise ValueError("NASA SoH feature_names.joblib is empty.")
    if hasattr(model, "n_features_in_") and model.n_features_in_ != len(feature_names):
        raise ValueError(
            "NASA SoH model expects "
            f"{model.n_features_in_} features, but feature_names.joblib "
            f"contains {len(feature_names)}."
        )
    return model, feature_names


def predict_nasa_soh(battery_df):
    """Predict NASA cycle-level SoH with the separately validated Extra Trees model.

    Feature aggregation and ordering match NASA_SoH_LOBO_Validation.ipynb.
    B0025 is the independent final test battery; other batteries are training
    batteries for this final fitted model and must not be presented as held-out
    performance estimates.
    """
    model, feature_names = load_nasa_soh_lobo_assets()

    required_columns = {
        "battery_id", "cycle_number", "time", "voltage", "current",
        "temperature", "ambient_temperature", "SoH"
    }
    missing_columns = sorted(required_columns - set(battery_df.columns))
    if missing_columns:
        raise KeyError(
            "NASA SoH prediction is missing required columns: "
            + ", ".join(missing_columns)
        )

    cycle_data = (
        battery_df.groupby(["battery_id", "cycle_number"], as_index=False)
        .agg(
            voltage_mean=("voltage", "mean"),
            voltage_min=("voltage", "min"),
            voltage_max=("voltage", "max"),
            current_mean=("current", "mean"),
            temperature_mean=("temperature", "mean"),
            temperature_max=("temperature", "max"),
            duration=("time", lambda values: float(values.max() - values.min())),
            ambient_mean=("ambient_temperature", "mean"),
            voltage_std=("voltage", "std"),
            current_std=("current", "std"),
            temperature_std=("temperature", "std"),
            Actual_SoH=("SoH", "first"),
        )
        .sort_values(["battery_id", "cycle_number"])
        .reset_index(drop=True)
    )

    missing_features = [name for name in feature_names if name not in cycle_data.columns]
    if missing_features:
        raise ValueError(
            "The saved NASA SoH model requires unavailable features: "
            + ", ".join(missing_features)
        )

    feature_frame = cycle_data.loc[:, feature_names]
    feature_values = feature_frame.to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        bad_counts = feature_frame.isna().sum()
        bad_features = bad_counts[bad_counts > 0].to_dict()
        raise ValueError(
            "NASA SoH cycle features contain missing or non-finite values. "
            f"Check these features: {bad_features or 'unknown'}"
        )

    cycle_data["Predicted SoH"] = model.predict(feature_values).astype(float)
    cycle_data.rename(columns={"Actual_SoH": "Actual SoH"}, inplace=True)
    return cycle_data


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


# ============================================================
# OXFORD DATASET — VERIFIED GRU PREDICTION FUNCTIONS
# ============================================================

OXFORD_SOC_FEATURES = ["voltage", "temperature"]

OXFORD_SOH_FEATURES = [
    "voltage_mean",
    "voltage_min",
    "voltage_max",
    "temperature_mean",
    "temperature_max",
    "discharge_duration"
]


def predict_oxford_soc(battery_df):
    model = load_model("GRU_SoC_Oxford.keras")
    scaler_X = load_scaler("scaler_X_oxford.pkl")
    scaler_soc = load_scaler("scaler_soc_oxford.pkl")

    results = []

    for (battery_id, cycle_number), group in battery_df.groupby(
        ["battery_id", "cycle_number"]
    ):
        group = group.sort_values("time_elapsed").reset_index(drop=True)

        if len(group) <= WINDOW_SIZE:
            continue

        features = scaler_X.transform(
            group[OXFORD_SOC_FEATURES]
        )

        windows = np.array([
            features[i:i + WINDOW_SIZE]
            for i in range(len(features) - WINDOW_SIZE)
        ])

        predictions_scaled = model.predict(
            windows, batch_size=2048, verbose=0
        ).reshape(-1, 1)

        predictions = scaler_soc.inverse_transform(
            predictions_scaled
        ).flatten()

        for i, prediction in enumerate(predictions):
            target_row = group.iloc[i + WINDOW_SIZE]

            results.append({
                "battery_id": battery_id,
                "cycle_number": cycle_number,
                "time_elapsed": target_row["time_elapsed"],
                "Actual SoC": target_row["SoC"],
                "Predicted SoC": prediction
            })

    return pd.DataFrame(results)


def predict_oxford_soh(battery_df):
    model = load_model("GRU_SoH_Oxford.keras")
    scaler_X = load_scaler("scaler_cycle_X_oxford.pkl")
    scaler_soh = load_scaler("scaler_cycle_soh_oxford.pkl")

    cycle_data = battery_df.groupby(
        ["battery_id", "cycle_number"]
    ).agg(
        voltage_mean=("voltage", "mean"),
        voltage_min=("voltage", "min"),
        voltage_max=("voltage", "max"),
        temperature_mean=("temperature", "mean"),
        temperature_max=("temperature", "max"),
        discharge_duration=("time_elapsed", "max"),
        Actual_SoH=("SoH", "first")
    ).reset_index()

    features = scaler_X.transform(
        cycle_data[OXFORD_SOH_FEATURES]
    )

    sequence_features = features.reshape(
        -1, 1, len(OXFORD_SOH_FEATURES)
    )

    predictions_scaled = model.predict(
        sequence_features, verbose=0
    ).reshape(-1, 1)

    cycle_data["Predicted SoH"] = scaler_soh.inverse_transform(
        predictions_scaled
    ).flatten()

    cycle_data.rename(
        columns={"Actual_SoH": "Actual SoH"},
        inplace=True
    )

    return cycle_data

