from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import altair as alt

from sklearn.metrics import mean_absolute_error, root_mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "listing.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "model.pkl"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Airbnb Prediction Monitor")

try:
    df = load_data()
    model = load_model()

    # Remove rows without actual price
    df = df.dropna(subset=["price"]).copy()

    st.success("Dataset and model loaded successfully!")

    st.subheader("Baseline Dataset overview")

    col1, col2 = st.columns(2)

    col1.metric("Number of listings", len(df))
    col2.metric("Number of features", len(df.columns)-2)

    st.write("Dataset columns:")
    st.write(df.columns.tolist())

    st.write("Sample data:")
    st.dataframe(df.head())

    FEATURES = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "neighbourhood_cleansed",
        "property_type",
        "room_type"
    ]

    missing_features = set(FEATURES) - set(df.columns)

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    baseline_df = df.copy()
    baseline_df["prediction"] = model.predict(baseline_df[FEATURES])
    st.subheader("Upload dataset for prediction")

    new_file = st.file_uploader(
        "Upload New data CSV",
        type=["csv"],
        key="new_data"
    )

    if new_file is not None:
        new_df = pd.read_csv(new_file)

        missing_features = set(FEATURES) - set(new_df.columns)

        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")

        new_df["prediction"] = model.predict(new_df[FEATURES])

        st.success("New data predictions generated successfully!")
    else:
        st.info("Please upload a New data CSV file.")
        st.stop()

    baseline_export = baseline_df.copy()
    baseline_export["sample"] = "Baseline"

    new_export = new_df.copy()
    new_export["sample"] = "New data"

    export_df = pd.concat(
        [baseline_export, new_export],
        ignore_index=True
    )

    csv = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download predictions CSV",
        data=csv,
        file_name="airbnb_predictions.csv",
        mime="text/csv"
    )

    st.success("Predictions generated successfully!")
    col1, col2, col3 = st.columns(3)

    col1.metric("Baseline predictions", len(baseline_df))
    col2.metric("New data predictions", len(new_df))
    col3.metric(
        "Total predictions",
        len(baseline_df) + len(new_df)
    )

    st.subheader("Baseline vs New data")

    # Summary statistics
    stats = pd.DataFrame({
        "Baseline": baseline_df["prediction"].describe(),
        "New data": new_df["prediction"].describe()
    })

    st.dataframe(stats)

    st.subheader("Prediction distribution")

    hist_data = pd.concat([
        baseline_df[["prediction"]].assign(sample="Baseline"),
        new_df[["prediction"]].assign(sample="New data")
    ])

    histogram = alt.Chart(hist_data).mark_bar(opacity=0.6).encode(
        x=alt.X("prediction:Q", bin=alt.Bin(maxbins=30), title="Predicted price"),
        y=alt.Y("count()", title="Number of listings"),
        color=alt.Color("sample:N", title="Dataset"),
        tooltip=["sample:N", "count()"]
    ).properties(
        title="Distribution of predicted prices",
        height=400
    )

    st.altair_chart(histogram, use_container_width=True)

    st.subheader("Prediction spread comparison")

    boxplot = alt.Chart(hist_data).mark_boxplot(
        extent="min-max"
    ).encode(
        x=alt.X("sample:N", title="Dataset"),
        y=alt.Y("prediction:Q", title="Predicted price"),
        color=alt.Color("sample:N", title="Dataset"),
        tooltip=["sample:N"]
    ).properties(
        title="Boxplot of predicted prices",
        height=400
    )

    st.altair_chart(boxplot, use_container_width=True)

    st.subheader("Model performance")

    if "price" in baseline_df.columns:

        baseline_mae = mean_absolute_error(
            baseline_df["price"],
            baseline_df["prediction"]
        )

        baseline_rmse = root_mean_squared_error(
            baseline_df["price"],
            baseline_df["prediction"]
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Baseline MAE", f"{baseline_mae:.2f}")
            st.metric("Baseline RMSE", f"{baseline_rmse:.2f}")

        with col2:
            st.info(
                "Actual prices are unavailable for New data. "
                "MAE and RMSE cannot be calculated."
            )

    else:
        st.info(
            "Actual prices are not available. "
            "Model quality metrics cannot be calculated."
        )

except FileNotFoundError as e:
    st.error(f"File not found: {e}")

except Exception as e:
    st.error(f"An error occurred: {e}")

