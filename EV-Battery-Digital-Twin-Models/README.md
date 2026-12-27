# EV Battery Digital Twin

An AI-based battery monitoring project for estimating State of Charge (SoC)
and State of Health (SoH) using NASA, Oxford and CALCE battery datasets.

## Project Features

- Battery SoC prediction using deep learning.
- Battery SoH prediction using deep learning and ensemble learning.
- NASA, Oxford and CALCE dataset analysis.
- Leave-One-Battery-Out (LOBO) evaluation.
- Interactive Streamlit dashboard.
- Explainable AI using SHAP, LIME and feature importance.
- Cross-dataset experimentation.

## Datasets

1. NASA Battery Dataset
2. Oxford Battery Dataset
3. CALCE Battery Dataset

Dataset files are not included in this repository. Obtain them from their
respective sources and place them in the documented project directories.

## Model Results

| Dataset | Target | Model | MAE (%) | RMSE (%) | R2 |
|---|---|---|---:|---:|---:|
| NASA B0025 | SoC | GRU | 0.4741 | 0.8579 | 0.998980 |
| NASA B0025 | SoH | Extra Trees | 0.8651 | 1.0342 | 0.238296 |
| Oxford Cell8 | SoC | GRU | 0.5354 | 0.7026 | 0.999389 |
| Oxford Cell8 | SoH | GRU | 0.2117 | 0.2681 | 0.998444 |
| CALCE CS2_35 | SoH | Extra Trees | 0.7035 | 1.2863 | 0.994200 |

NASA Extra Trees SoH was selected using 11-battery LOBO development
validation (macro-MAE 1.9508%) and evaluated on the separate B0025
holdout containing 28 cycles.

CALCE SoH is a capacity-based proxy. Results from different datasets
and test protocols should not be directly ranked against each other.

## Explainable AI

- NASA: Incremental SHAP results for an earlier LSTM SoC experiment.
- Oxford: Kernel SHAP and LIME for GRU SoH.
- CALCE: Extra Trees feature importance.

Feature importance indicates predictive contribution, not causality.

## Project Structure

EV-Battery-Digital-Twin/
|
|-- notebooks/
|   |-- 01_NASA_pipeline.ipynb
|   |-- 02_Oxford_pipeline.ipynb
|   |-- 03_CALCE_pipeline.ipynb
|
|-- dashboard/
|   |-- app.py
|   |-- data_loader.py
|   |-- model_predictor.py
|
|-- results/
|-- cross_dataset_experiment/
|-- README.md
|-- requirements.txt
|-- .gitignore

## Installation

Install the dependencies:

    pip install -r requirements.txt

## Run Dashboard

Set BATTERY_PROJECT_PATH to the project root containing the data,
saved_models and results directories.

Then run:

    streamlit run dashboard/app.py

Selected deployment models and scaler files are included in this repository.
The raw datasets are excluded and must be obtained separately. Place them
in the documented data directories before running the complete dashboard.

## Limitations

- NASA SoH performance varies across held-out batteries.
- The NASA B0025 holdout has a narrow SoH range.
- CALCE SoH is derived from discharge capacity.
- CALCE currently supports cycle-level SoH, not SoC prediction.
- Cross-dataset performance depends on dataset characteristics.

## Technologies

Python, TensorFlow, Scikit-learn, Pandas, NumPy, Streamlit,
Plotly, SHAP and LIME.
