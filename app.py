import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import DataLoader
from src.forecast import Forecaster
from src.evaluate import Evaluator

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------

st.set_page_config(
    page_title="Airline Passenger Forecaster",
    page_icon="✈️",
    layout="wide"
)

# ------------------------------------------------
# Custom CSS
# ------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8f9fa;
}

div.stButton > button:first-child {
    background-color: #007bff;
    color: white;
    width: 100%;
    border-radius: 8px;
    height: 3em;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------

with st.sidebar:
    try:
        st.image("assets/201623.png", width=120)
    except:
        st.warning("Logo not found.")

    st.title("⚙ Settings")

    future_months = st.slider(
        "Forecast Horizon (Months)",
        min_value=1,
        max_value=24,
        value=12
    )

# ------------------------------------------------
# Load Data
# ------------------------------------------------

loader = DataLoader("data/airline-passengers.csv")
df = loader.load_data()

# Convert month column to datetime

df["month"] = pd.to_datetime(df["month"])

# Rename for compatibility

df.rename(columns={"total_passengers": "Passengers"}, inplace=True)

# Set month as index

df.set_index("month", inplace=True)

# ------------------------------------------------
# Header
# ------------------------------------------------

st.title("✈ Airline Passenger Forecasting using RNN")
st.caption("Historical Analysis and Future Passenger Prediction")

# ------------------------------------------------
# Tabs
# ------------------------------------------------

tab1, tab2 = st.tabs(
    ["📈 Model Performance", "📊 Exploratory Data Analysis"]
)

# ------------------------------------------------
# Model Performance
# ------------------------------------------------

with tab1:

    st.subheader("Evaluation Metrics")

    try:
        mae, mse, rmse = Evaluator().evaluate()

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", f"{mae:.2f}")
        c2.metric("MSE", f"{mse:.2f}")
        c3.metric("RMSE", f"{rmse:.2f}")

    except Exception as e:
        st.error(f"Unable to load evaluation metrics.\n\n{e}")

# ------------------------------------------------
# EDA
# ------------------------------------------------

with tab2:

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Dataset")
        st.dataframe(df)

    with col2:

        st.subheader("Historical Passenger Trend")

        fig = px.line(
            df,
            x=df.index,
            y="Passengers",
            markers=True,
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Passengers"
        )

        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------
# Forecast Section
# ------------------------------------------------

st.markdown("---")

st.header("🔮 Future Forecast")

if st.button("Run Forecast"):

    try:

        with st.spinner("Generating prediction..."):

            forecaster = Forecaster()

            future = forecaster.forecast(future_months)

            last_date = df.index[-1]

            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=future_months,
                freq="MS"
            )

            forecast_df = pd.DataFrame({
                "Month": future_dates,
                "Predicted Passengers": future.flatten()
            })

        st.success("Forecast generated successfully!")

        left, right = st.columns([1, 2])

        with left:

            st.subheader("Forecast Values")

            st.dataframe(forecast_df)

            csv = forecast_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "📥 Download CSV",
                csv,
                "forecast_results.csv",
                "text/csv"
            )

        with right:

            st.subheader("Historical vs Forecast")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Passengers"],
                    mode="lines",
                    name="Historical"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=forecast_df["Month"],
                    y=forecast_df["Predicted Passengers"],
                    mode="lines+markers",
                    name="Forecast"
                )
            )

            fig.update_layout(
                template="plotly_white",
                xaxis_title="Month",
                yaxis_title="Passengers"
            )

            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:

        st.error(f"Forecast failed.\n\n{e}")