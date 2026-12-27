
import os
import pandas as pd

PROJECT_PATH = os.environ.get("BATTERY_PROJECT_PATH", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PROCESSED_PATH = os.path.join(
    PROJECT_PATH, "data", "processed"
)

CALCE_PATH = os.path.join(
    PROJECT_PATH, "data", "CALCE", "processed"
)


def load_dataset(dataset_name):

    if dataset_name == "NASA":
        filename = "nasa_clean_final.csv"

    elif dataset_name == "Oxford":
        filename = "oxford_clean_final.csv"

    else:
        raise ValueError("Unknown dataset")

    path = os.path.join(PROCESSED_PATH, filename)

    return pd.read_csv(path)


def load_calce_dataset():

    path = os.path.join(
        CALCE_PATH, "CALCE_charging_features.csv"
    )

    return pd.read_csv(path)


def get_battery_list(df):

    return sorted(df["battery_id"].unique().tolist())


def get_battery_data(df, battery_id):

    return df[df["battery_id"] == battery_id].copy()


def get_battery_summary(battery_df):

    return {
        "total_rows": len(battery_df),
        "total_cycles": battery_df["cycle_number"].nunique(),
        "average_soc": battery_df["SoC"].mean(),
        "average_soh": battery_df["SoH"].mean(),
        "minimum_temperature": battery_df["temperature"].min(),
        "maximum_temperature": battery_df["temperature"].max()
    }
