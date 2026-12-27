
import os
import sys

import streamlit as st
import pandas as pd
import plotly.express as px

# Ensure dashboard modules can be imported
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

from data_loader import (
    load_dataset,
    load_calce_dataset,
    get_battery_list,
    get_battery_data,
    get_battery_summary
)

st.set_page_config(
    page_title="Battery Digital Twin",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Battery Digital Twin")
st.caption(
    "AI-Based Battery State of Charge and State of Health Monitoring"
)

st.sidebar.header("Battery Selection")

dataset_name = st.sidebar.selectbox(
    "Select Dataset",
    ["NASA", "Oxford", "CALCE"]
)


# Explainability artifacts (precomputed; dashboard does not rerun SHAP/LIME)
PROJECT_PATH = os.environ.get("BATTERY_PROJECT_PATH", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _read_xai_csv(relative_path):
    path = os.path.join(PROJECT_PATH, relative_path)
    if not os.path.isfile(path):
        return None
    return pd.read_csv(path)


def render_nasa_xai():
    st.divider()
    st.header("Explainability — NASA")
    st.warning(
        "The available NASA SHAP artifact explains an earlier LSTM SoC experiment. "
        "The deployed dashboard models are GRU for SoC and Extra Trees for SoH; "
        "therefore this chart must not be interpreted as an explanation of either deployed model."
    )
    with st.expander("View NASA incremental SHAP results", expanded=False):
        xai = _read_xai_csv("results/nasa_incremental_shap_lstm_soc.csv")
        if xai is None:
            st.info("NASA SHAP results file was not found.")
            return
        if "checkpoint_cycle" not in xai.columns:
            st.warning("NASA SHAP file does not contain checkpoint_cycle.")
            return
        feature_cols = [c for c in xai.columns if c != "checkpoint_cycle"]
        if not feature_cols:
            st.info("No feature attribution columns were found.")
            return
        long_xai = xai.melt(
            id_vars="checkpoint_cycle",
            value_vars=feature_cols,
            var_name="Feature",
            value_name="Mean absolute SHAP"
        )
        fig = px.line(
            long_xai,
            x="checkpoint_cycle",
            y="Mean absolute SHAP",
            color="Feature",
            markers=True,
            title="NASA incremental SHAP magnitudes — LSTM SoC experiment"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Values show stored feature attribution magnitudes at seven checkpoints. "
            "They describe that LSTM experiment, not the current GRU/Extra Trees predictions."
        )
        st.dataframe(xai, use_container_width=True, hide_index=True)


def render_oxford_xai():
    st.divider()
    st.header("Explainability — Oxford SoH (GRU)")
    with st.expander("View global SHAP and local LIME explanations", expanded=False):
        shap_df = _read_xai_csv("results/oxford_shap_gru_soh.csv")
        lime_df = _read_xai_csv("results/oxford_lime_gru_soh.csv")
        if shap_df is not None and {"Feature", "Mean_Absolute_SHAP"}.issubset(shap_df.columns):
            shap_plot = shap_df.sort_values("Mean_Absolute_SHAP", ascending=True)
            fig_shap = px.bar(
                shap_plot,
                x="Mean_Absolute_SHAP",
                y="Feature",
                orientation="h",
                title="Oxford GRU SoH — Global mean absolute SHAP"
            )
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption(
                "Kernel SHAP summary based on 20 background samples and 10 explained test samples. "
                "Mean absolute SHAP indicates attribution magnitude, not direction or causation."
            )
            st.dataframe(shap_df, use_container_width=True, hide_index=True)
        else:
            st.info("Oxford SHAP results are unavailable or have an unexpected format.")

        st.divider()
        if lime_df is not None and {"Feature", "Contribution"}.issubset(lime_df.columns):
            lime_plot = lime_df.sort_values("Contribution", ascending=True)
            fig_lime = px.bar(
                lime_plot,
                x="Contribution",
                y="Feature",
                orientation="h",
                title="Oxford GRU SoH — LIME local contributions"
            )
            fig_lime.add_vline(x=0, line_dash="dash")
            st.plotly_chart(fig_lime, use_container_width=True)
            st.caption(
                "LIME explains one test example (test index 0) using 1,000 perturbed samples. "
                "Positive/negative signs indicate local contribution direction for that example only."
            )
            st.dataframe(lime_df, use_container_width=True, hide_index=True)
        else:
            st.info("Oxford LIME results are unavailable or have an unexpected format.")

        metadata_path = os.path.join(PROJECT_PATH, "results/oxford_lime_gru_soh_metadata.json")
        if os.path.isfile(metadata_path):
            import json
            with open(metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            c1, c2 = st.columns(2)
            c1.metric("LIME explained actual SoH", f"{meta.get('actual_soh', float('nan')):.4f}%")
            c2.metric("LIME explained predicted SoH", f"{meta.get('predicted_soh', float('nan')):.4f}%")
            st.caption("These two values refer only to the single LIME example, not the full test-set metrics.")


def render_calce_xai():
    st.divider()
    st.header("Explainability — CALCE Extra Trees")
    with st.expander("View CALCE feature importance", expanded=False):
        importance_df = _read_xai_csv("results/CALCE/CALCE_feature_importance.csv")
        if importance_df is None or not {"Feature", "Importance"}.issubset(importance_df.columns):
            st.info("CALCE feature-importance results are unavailable or have an unexpected format.")
            return
        top = importance_df.sort_values("Importance", ascending=False).head(15).sort_values("Importance")
        fig = px.bar(
            top,
            x="Importance",
            y="Feature",
            orientation="h",
            title="CALCE Extra Trees — Top 15 feature importances"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "These are model-based predictive importance scores, not causal effects. "
            "Cycle identifiers and charge-duration features can encode battery ageing or protocol progression."
        )
        st.dataframe(importance_df.sort_values("Importance", ascending=False), use_container_width=True, hide_index=True)


if dataset_name == "CALCE":

    st.subheader("CALCE Dataset | Battery SoH Monitoring")

    @st.cache_data(show_spinner=False)
    def load_calce_dashboard_data():

        cycle_path = os.path.join(
            PROJECT_PATH,
            "data", "CALCE", "processed",
            "CALCE_cycle_level_SoH.csv"
        )

        prediction_path = os.path.join(
            PROJECT_PATH,
            "results", "CALCE",
            "CALCE_LOBO_predictions.csv"
        )

        cycle_df = pd.read_csv(cycle_path)
        prediction_df = pd.read_csv(prediction_path)

        return cycle_df, prediction_df


    try:

        cycle_df, prediction_df = load_calce_dashboard_data()

        batteries = sorted(
            cycle_df["Battery_ID"].unique().tolist()
        )

        battery_id = st.sidebar.selectbox(
            "Select CALCE Battery",
            batteries
        )

        battery_cycles = (
            cycle_df[
                cycle_df["Battery_ID"] == battery_id
            ]
            .copy()
            .reset_index(drop=True)
        )

        # Use only the held-out Extra Trees predictions
        et_predictions = prediction_df[
            (prediction_df["Model"] == "Extra Trees")
            &
            (prediction_df["Battery_ID"] == battery_id)
        ].copy().reset_index(drop=True)

        # Verify actual SoH alignment before plotting
        if len(battery_cycles) != len(et_predictions):
            raise ValueError(
                "Cycle count and prediction count do not match."
            )

        import numpy as np

        if not np.allclose(
            battery_cycles["SoH_Percent"].to_numpy(),
            et_predictions["Actual_SoH"].to_numpy(),
            rtol=0,
            atol=1e-8
        ):
            raise ValueError(
                "Actual SoH values do not align with predictions."
            )

        battery_cycles["Predicted_SoH"] = (
            et_predictions["Predicted_SoH"].to_numpy()
        )

        # Calculate held-out evaluation metrics
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score
        )

        actual = battery_cycles["SoH_Percent"]
        predicted = battery_cycles["Predicted_SoH"]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Cycles",
            f"{len(battery_cycles):,}"
        )

        col2.metric(
            "Average SoH",
            f"{actual.mean():.2f}%"
        )

        col3.metric(
            "Latest SoH",
            f"{actual.iloc[-1]:.2f}%"
        )

        col4.metric(
            "LOBO MAE",
            f"{mae:.4f}%"
        )

        st.divider()

        # Historical SoH monitoring
        st.subheader("Battery Historical SoH")

        fig_history = px.line(
            battery_cycles,
            x="Global_Cycle_ID",
            y="SoH_Percent",
            title=f"{battery_id} — Historical Battery SoH"
        )

        fig_history.update_layout(
            xaxis_title="Global Cycle ID",
            yaxis_title="SoH (%)"
        )

        st.plotly_chart(
            fig_history,
            use_container_width=True
        )

        st.divider()

        # AI prediction section
        st.subheader("AI-Based SoH Prediction")

        st.caption(
            "Extra Trees predictions from Leave-One-Battery-Out "
            "evaluation. Each selected battery was held out during "
            "its corresponding model evaluation."
        )

        fig_prediction = px.line(
            battery_cycles,
            x="Global_Cycle_ID",
            y=["SoH_Percent", "Predicted_SoH"],
            labels={
                "Global_Cycle_ID": "Global Cycle ID",
                "value": "SoH (%)",
                "variable": "Measurement"
            },
            title=f"{battery_id} — Actual vs Predicted SoH"
        )

        st.plotly_chart(
            fig_prediction,
            use_container_width=True
        )

        st.markdown("### Held-Out Test Results — " + battery_id)

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", f"{mae:.4f}%")
        c2.metric("RMSE", f"{rmse:.4f}%")
        c3.metric("R²", f"{r2:.6f}")

        st.info(
            "CALCE currently supports cycle-level SoH monitoring "
            "and prediction. SoC and temperature predictions are "
            "not included because validated CALCE models for "
            "those targets are not available in this experiment."
        )

        st.divider()

        st.subheader("CALCE Battery Cycle Data")

        display_columns = [
            "Battery_ID",
            "Global_Cycle_ID",
            "Cycle_Index",
            "Discharge_Ah",
            "SoH_Percent",
            "Predicted_SoH"
        ]

        st.dataframe(
            battery_cycles[display_columns],
            use_container_width=True,
            hide_index=True
        )

        render_calce_xai()

    except Exception as error:

        st.error("CALCE dashboard could not be loaded.")
        st.exception(error)

else:

    @st.cache_data(show_spinner=False)
    def get_data(name):
        return load_dataset(name)

    @st.cache_data(show_spinner=False)
    def get_nasa_predictions(battery_df):
        from model_predictor import (
            predict_nasa_soc,
            predict_nasa_soh
        )

        soc_predictions = predict_nasa_soc(battery_df)
        soh_predictions = predict_nasa_soh(battery_df)

        return soc_predictions, soh_predictions

    df = get_data(dataset_name)

    batteries = get_battery_list(df)

    battery_id = st.sidebar.selectbox(
        "Select Battery",
        batteries
    )

    battery_df = get_battery_data(df, battery_id)
    summary = get_battery_summary(battery_df)

    st.subheader(f"{dataset_name} Dataset | {battery_id}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Cycles", summary["total_cycles"])
    col2.metric("Average SoC", f'{summary["average_soc"]:.2f}%')
    col3.metric("Average SoH", f'{summary["average_soh"]:.2f}%')
    col4.metric(
        "Temperature Range",
        f'{summary["minimum_temperature"]:.1f}–'
        f'{summary["maximum_temperature"]:.1f} °C'
    )

    st.divider()

    # Historical monitoring
    st.subheader("Battery Historical Monitoring")

    cycle_data = battery_df.groupby(
        "cycle_number"
    ).agg(
        SoC=("SoC", "mean"),
        SoH=("SoH", "first"),
        Temperature=("temperature", "mean"),
        Voltage=("voltage", "mean")
    ).reset_index()

    tab1, tab2, tab3 = st.tabs(
        ["State of Charge", "State of Health", "Temperature"]
    )

    with tab1:
        fig = px.line(
            cycle_data,
            x="cycle_number",
            y="SoC",
            title="Historical Battery State of Charge"
        )
        fig.update_yaxes(title="SoC (%)")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = px.line(
            cycle_data,
            x="cycle_number",
            y="SoH",
            title="Historical Battery State of Health"
        )
        fig.update_yaxes(title="SoH (%)")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fig = px.line(
            cycle_data,
            x="cycle_number",
            y="Temperature",
            title="Average Battery Temperature"
        )
        fig.update_yaxes(title="Temperature (°C)")
        st.plotly_chart(fig, use_container_width=True)

    # AI prediction section
    st.divider()
    st.subheader("🤖 AI-Based Battery Predictions")

    if dataset_name == "NASA":

        st.caption(
            "NASA SoC uses the saved GRU model. NASA cycle-level SoH uses the "
            "separately validated Extra Trees model. The dashboard does not retrain models."
        )

        try:
            with st.spinner("Generating AI predictions. Please wait..."):
                soc_predictions, soh_predictions = get_nasa_predictions(
                    battery_df
                )

            st.success("AI predictions generated successfully.")

            # SoC prediction chart: average values per cycle
            st.markdown("### AI State of Charge Prediction")

            if not soc_predictions.empty:
                soc_plot = soc_predictions.groupby(
                    "cycle_number"
                )[["Actual SoC", "Predicted SoC"]].mean().reset_index()

                fig_soc = px.line(
                    soc_plot,
                    x="cycle_number",
                    y=["Actual SoC", "Predicted SoC"],
                    labels={
                        "cycle_number": "Cycle Number",
                        "value": "SoC (%)",
                        "variable": "Measurement"
                    },
                    title="Actual vs Predicted SoC (Cycle Average)"
                )

                st.plotly_chart(fig_soc, use_container_width=True)
            else:
                st.warning("No SoC predictions are available for this battery.")

            # SoH prediction chart
            st.markdown("### AI State of Health Prediction — Extra Trees")
            st.caption(
                "The Extra Trees model was selected using Leave-One-Battery-Out "
                "validation on 11 development batteries. B0025 was kept separate "
                "for the final holdout test. Predictions for other batteries are "
                "not independent test results because they were used during model fitting."
            )

            if not soh_predictions.empty:
                fig_soh = px.line(
                    soh_predictions,
                    x="cycle_number",
                    y=["Actual SoH", "Predicted SoH"],
                    labels={
                        "cycle_number": "Cycle Number",
                        "value": "SoH (%)",
                        "variable": "Measurement"
                    },
                    title="Actual vs Predicted SoH"
                )

                st.plotly_chart(fig_soh, use_container_width=True)
            else:
                st.warning("No SoH predictions are available for this battery.")

            # Show test metrics only for the held-out test battery
            if battery_id == "B0025":

                from model_predictor import calculate_metrics

                st.markdown("### Held-Out Test Results — B0025")

                if not soc_predictions.empty:
                    soc_metrics = calculate_metrics(
                        soc_predictions["Actual SoC"],
                        soc_predictions["Predicted SoC"]
                    )

                    st.markdown("**SoC — GRU Model**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f'{soc_metrics["MAE"]:.4f}%')
                    c2.metric("RMSE", f'{soc_metrics["RMSE"]:.4f}%')
                    c3.metric("R²", f'{soc_metrics["R2"]:.6f}')

                if not soh_predictions.empty:
                    soh_metrics = calculate_metrics(
                        soh_predictions["Actual SoH"],
                        soh_predictions["Predicted SoH"]
                    )

                    st.markdown("**SoH — Extra Trees Model (cycle-level)**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f'{soh_metrics["MAE"]:.4f}%')
                    c2.metric("RMSE", f'{soh_metrics["RMSE"]:.4f}%')
                    c3.metric("R²", f'{soh_metrics["R2"]:.6f}')

                    if soh_metrics["R2"] < 0:
                        st.warning(
                            "The SoH R² score is negative on this held-out battery. "
                            "Report the limitation honestly; do not interpret MAE alone."
                        )

            else:
                st.info(
                    "B0025 is the independent final test battery. Accuracy metrics "
                    "are shown only for B0025. The other 11 batteries were used to "
                    "select and fit the Extra Trees SoH model."
                )

        except Exception as error:
            st.error("AI prediction could not be completed.")
            st.exception(error)

    else:

        st.caption(
            "Predictions use the existing trained Oxford GRU models "
            "and saved scalers. No model retraining is performed."
        )

        @st.cache_data(show_spinner=False)
        def get_oxford_predictions(battery_df):
            from model_predictor import (
                predict_oxford_soc,
                predict_oxford_soh
            )

            soc_predictions = predict_oxford_soc(battery_df)
            soh_predictions = predict_oxford_soh(battery_df)

            return soc_predictions, soh_predictions

        try:
            with st.spinner("Generating Oxford AI predictions..."):
                soc_predictions, soh_predictions = get_oxford_predictions(
                    battery_df
                )

            st.success("Oxford AI predictions generated successfully.")

            st.markdown("### AI State of Charge Prediction")

            if not soc_predictions.empty:
                soc_plot = soc_predictions.groupby(
                    "cycle_number"
                )[["Actual SoC", "Predicted SoC"]].mean().reset_index()

                fig_soc = px.line(
                    soc_plot,
                    x="cycle_number",
                    y=["Actual SoC", "Predicted SoC"],
                    labels={
                        "cycle_number": "Cycle Number",
                        "value": "SoC (%)",
                        "variable": "Measurement"
                    },
                    title="Oxford Actual vs Predicted SoC"
                )

                st.plotly_chart(fig_soc, use_container_width=True)
            else:
                st.warning("No Oxford SoC predictions are available.")

            st.markdown("### AI State of Health Prediction")

            if not soh_predictions.empty:
                fig_soh = px.line(
                    soh_predictions,
                    x="cycle_number",
                    y=["Actual SoH", "Predicted SoH"],
                    labels={
                        "cycle_number": "Cycle Number",
                        "value": "SoH (%)",
                        "variable": "Measurement"
                    },
                    title="Oxford Actual vs Predicted SoH"
                )

                st.plotly_chart(fig_soh, use_container_width=True)
            else:
                st.warning("No Oxford SoH predictions are available.")

            if battery_id == "Cell8":

                from model_predictor import calculate_metrics

                st.markdown("### Held-Out Test Results — Cell8")

                if not soc_predictions.empty:
                    soc_metrics = calculate_metrics(
                        soc_predictions["Actual SoC"],
                        soc_predictions["Predicted SoC"]
                    )

                    st.markdown("**SoC — GRU Model**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f'{soc_metrics["MAE"]:.4f}%')
                    c2.metric("RMSE", f'{soc_metrics["RMSE"]:.4f}%')
                    c3.metric("R²", f'{soc_metrics["R2"]:.6f}')

                if not soh_predictions.empty:
                    soh_metrics = calculate_metrics(
                        soh_predictions["Actual SoH"],
                        soh_predictions["Predicted SoH"]
                    )

                    st.markdown("**SoH — GRU Model**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f'{soh_metrics["MAE"]:.4f}%')
                    c2.metric("RMSE", f'{soh_metrics["RMSE"]:.4f}%')
                    c3.metric("R²", f'{soh_metrics["R2"]:.6f}')

            else:
                st.info(
                    "Cell8 is the held-out Oxford test battery. "
                    "Accuracy metrics are displayed only for Cell8."
                )

        except Exception as error:
            st.error("Oxford AI prediction could not be completed.")
            st.exception(error)


    # Dataset-specific precomputed explainability results
    if dataset_name == "NASA":
        render_nasa_xai()
    elif dataset_name == "Oxford":
        render_oxford_xai()

    # Cross-Dataset Model Performance Comparison
    st.divider()
    st.header("NASA vs Oxford — Model Performance Comparison")

    st.write(
        "Comparison of held-out test results from NASA battery B0025 "
        "and Oxford battery Cell8."
    )

    comparison_data = pd.DataFrame([
        {
            "Dataset": "NASA",
            "Test Battery": "B0025",
            "Target": "SoC",
            "Model": "GRU",
            "MAE (%)": 0.4741,
            "RMSE (%)": 0.8579,
            "R2": 0.998980
        },
        {
            "Dataset": "NASA",
            "Test Battery": "B0025",
            "Target": "SoH",
            "Model": "Extra Trees",
            "MAE (%)": 0.865129,
            "RMSE (%)": 1.034231,
            "R2": 0.238296
        },
        {
            "Dataset": "Oxford",
            "Test Battery": "Cell8",
            "Target": "SoC",
            "Model": "GRU",
            "MAE (%)": 0.5354,
            "RMSE (%)": 0.7026,
            "R2": 0.999389
        },
        {
            "Dataset": "Oxford",
            "Test Battery": "Cell8",
            "Target": "SoH",
            "Model": "GRU",
            "MAE (%)": 0.2117,
            "RMSE (%)": 0.2681,
            "R2": 0.998444
        }
    ])

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Note: Results use different datasets and held-out batteries, so direct "
        "cross-dataset ranking is not appropriate. NASA SoH Extra Trees was selected "
        "using 11-battery LOBO validation (macro-MAE 1.9508%) and evaluated once "
        "on the separate B0025 holdout (28 cycles)."
    )

    # Cycle data table
    st.divider()
    st.subheader("Battery Cycle Data")

    st.dataframe(
        cycle_data,
        use_container_width=True
    )
