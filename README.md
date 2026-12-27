# EV Battery Digital Twin

An AI-based battery monitoring project for estimating State of Charge (SoC)
and State of Health (SoH) using NASA, Oxford and CALCE battery datasets.

## Project Features

- Battery SoC prediction using deep learning.
- Battery SoH prediction using deep learning and ensemble learning.
- NASA, Oxford and CALCE dataset analysis.
- Leave-One-Battery-Out (LOBO) evaluation.
- NASA–Oxford cross-dataset SoH transfer experiments.
- Interactive Streamlit dashboard.
- Explainable AI using SHAP, LIME and feature importance.

## Datasets

1. NASA Battery Dataset
2. Oxford Battery Dataset
3. CALCE Battery Dataset

Dataset files are not included in this repository. The dashboard currently
retrieves the configured processed CSV datasets from Google Drive using a
read-only service account. Keep credentials in Streamlit Secrets or a local
secrets file that is excluded from Git.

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

## Cross-Dataset SoH Transfer

The cross-dataset experiment trains on the complete source dataset and tests
on the separate target dataset, without target-domain fine-tuning. The
within-dataset 4-fold GroupKFold evaluation is a separate experiment and is
not the validation protocol for these transfer metrics.

| Transfer direction | Model | MAE (%) | RMSE (%) | R2 | Batteries better than baseline by MAE |
|---|---|---:|---:|---:|---:|
| NASA to Oxford | Extra Trees | 3.7943 | 4.5964 | 0.5479 | 8 of 8 |
| Oxford to NASA | Gradient Boosting | 8.8890 | 13.5809 | -0.4955 | 8 of 12 |

Transfer is asymmetric. Oxford-to-NASA has a negative aggregate R2,
so these results show limited cross-dataset generalization rather than
a universally transferable model.

## Explainable AI

- NASA: Incremental SHAP results for an earlier LSTM SoC experiment.
  This is not an explanation of the deployed NASA GRU SoC or Extra Trees SoH.
- Oxford: Kernel SHAP and LIME for GRU SoH.
- CALCE: Extra Trees feature importance.

Feature importance indicates predictive contribution, not causality.

## Project Structure 
```text

EV-Battery-Digital-Twin/
├── notebooks/
│   ├── 01_NASA_pipeline.ipynb
│   ├── 02_Oxford_pipeline.ipynb
│   ├── 03_CALCE_pipeline.ipynb
│   ├── 03_Oxford_Transformer_Evaluation.ipynb
│   └── NASA_SoH_LOBO_Validation.ipynb
├── dashboard/
│   ├── app.py
│   ├── data_loader.py
│   └── model_predictor.py
├── results/
│   ├── NASA/
│   ├── Oxford/
│   ├── CALCE/
│   ├── Cross_Dataset/
│   └── NASA_SoH_LOBO/
├── saved_models/
├── data/
├── EV-Battery-Digital-Twin-Models/
│   ├── README.md
│   ├── data/
│   │   └── processed/
│   └── saved_models/
├── README.md
├── requirements.txt
...
└── .gitignore
```

The five tracked notebook copies preserve their cleaned execution outputs.
They passed a notebook integrity audit confirming unique cell IDs, no saved
error outputs, and no detected credential patterns. This structural audit does
not by itself prove a fresh end-to-end execution; rerunning the pipelines
requires the authorized datasets and model artifacts.

## Reproducibility and Local Verification

Raw or private dataset files are not committed to Git. Selected trained
models and scaler artifacts are included in the repository under
`saved_models/` and `data/processed/`. The processed datasets are accessed
through the configured Google Drive read-only service account.
Do not commit service-account keys or secrets.

The dashboard source was syntax-checked and exercised in Google Colab with
Streamlit AppTest for all three dataset branches:
- NASA, including held-out battery B0025.
- Oxford, including held-out battery Cell8.
- CALCE, including battery CS2_35.

These are local integration checks. The hosted Streamlit application has been
deployed, but it has not been production-validated. The tracked notebooks preserve cleaned outputs and
passed the structural integrity audit; this is not proof of a fresh end-to-end
training run.

## Installation

Install the dependencies:

    pip install -r requirements.txt

## Run Dashboard

Set BATTERY_PROJECT_PATH to the project root containing the data,
saved_models and results directories.

Then run:

    streamlit run dashboard/app.py

Required model and scaler artifacts must be available in the project
directories. Dataset access also requires the configured Google Drive
service-account credentials.

## Limitations

- NASA SoH performance varies across held-out batteries.
- The NASA B0025 holdout has a narrow SoH range.
- The current NASA SHAP artifact explains an earlier LSTM experiment,
  not the deployed GRU/Extra Trees models.
- CALCE SoH is derived from discharge capacity.
- CALCE currently supports cycle-level SoH, not SoC prediction.
- Cross-dataset performance depends on dataset characteristics and is
  asymmetric in the current NASA–Oxford experiment.
- The project is a laboratory cell-level prototype, not an EV pack
  controller or a field-validated battery management system.

## Technologies

Python, TensorFlow, Scikit-learn, Pandas, NumPy, Streamlit,
Plotly, SHAP and LIME.
