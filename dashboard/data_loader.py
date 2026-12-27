import os
import tempfile

import pandas as pd
import streamlit as st

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from googleapiclient.errors import HttpError


DATASET_FILE_IDS = {
    "NASA": "129etIB_iGkY8uGWHOht7iB0hyzX1whsz",
    "Oxford": "10NhEPlr7isC1mXFmqPpmC-YpmbF0lt9n",
    "CALCE": "1Esw0euzqnjvH-T4tpNkeBH5LOFIR0V_g"
}


@st.cache_resource
def get_drive_service():

    credentials_info = dict(
        st.secrets["gcp_service_account"]
    )

    credentials = Credentials.from_service_account_info(
        credentials_info,
        scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )

    return build(
        "drive",
        "v3",
        credentials=credentials,
        cache_discovery=False
    )


@st.cache_resource(show_spinner="Loading battery dataset...")
def load_drive_csv(file_id):

    service = get_drive_service()

    request = service.files().get_media(
        fileId=file_id
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".csv",
            delete=False
        ) as temp_file:

            temp_path = temp_file.name

            downloader = MediaIoBaseDownload(
                temp_file,
                request,
                chunksize=8 * 1024 * 1024
            )

            done = False

            while not done:
                status, done = downloader.next_chunk()

        dataframe = pd.read_csv(temp_path)

        return dataframe

    except HttpError as error:
        raise RuntimeError(
            "Google Drive could not provide this dataset. "
            "Check the file ID and service account Viewer access."
        ) from error

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_dataset(dataset_name):

    if dataset_name not in ["NASA", "Oxford"]:
        raise ValueError("Unknown dataset")

    return load_drive_csv(
        DATASET_FILE_IDS[dataset_name]
    )


def load_calce_dataset():

    return load_drive_csv(
        DATASET_FILE_IDS["CALCE"]
    )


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
