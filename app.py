import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from model_pipeline import run_pipeline

st.set_page_config(
    page_title="Stock Market Predictor", layout="wide", page_icon="📈"
)
st.title("📈 Stock Market Prediction using Machine Learning")
st.markdown(
    "Compare next-day closing price forecasts across Naive Persistence, Linear Regression, Random Forest, and Stacked LSTM."
)

st.sidebar.header("User Input")
ticker = st.sidebar.text_input("Enter Stock Symbol", value="AAPL").strip().upper()
start_date = st.sidebar.date_input("Start Date", value=pd.Timestamp("2020-01-01"))
end_date = st.sidebar.date_input("End Date", value=pd.Timestamp.today())

if st.sidebar.button("Run Prediction"):
    if not ticker:
        st.warning("Please enter a valid stock ticker symbol.")
    elif start_date >= end_date:
        st.warning("Start Date must be earlier than End Date.")
    else:
        with st.spinner(f"Fetching data & evaluating models for {ticker}..."):
            try:
                results = run_pipeline(
                    ticker=ticker,
                    start=str(start_date),
                    end=str(end_date),
                    save_artifacts=False,
                )
                processed_df = results["df"]
                st.success(f"Data Loaded Successfully! ({len(processed_df)} engineered rows)")

                st.subheader("📊 Engineered Data & Moving Averages")
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.dataframe(
                        processed_df.tail(5)[
                            ["Date", "Close", "MA5", "MA20", "Volume"]
                        ],
                        hide_index=True,
                    )

                with col2:
                    fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
                    ax_hist.plot(
                        processed_df["Date"],
                        processed_df["Close"],
                        label="Close",
                        color="#1f77b4",
                    )
                    ax_hist.plot(
                        processed_df["Date"],
                        processed_df["MA5"],
                        label="MA 5",
                        color="#ff7f0e",
                    )
                    ax_hist.plot(
                        processed_df["Date"],
                        processed_df["MA20"],
                        label="MA 20",
                        color="#2ca02c",
                    )
                    ax_hist.set_title(f"{ticker} Closing Price with MA5 & MA20")
                    ax_hist.set_ylabel("Price")
                    ax_hist.legend()
                    ax_hist.grid(True, alpha=0.3)
                    st.pyplot(fig_hist)
                    plt.close(fig_hist)

                st.subheader("🎯 Model Evaluation Metrics")
                cols = st.columns(len(results["metrics"]))
                for metric, col in zip(results["metrics"], cols):
                    with col:
                        st.markdown(f"#### {metric['model']}")
                        st.metric("RMSE", f"{metric['rmse']:.2f}")
                        st.metric("MAE", f"{metric['mae']:.2f}")
                        st.metric("MSE", f"{metric['mse']:.2f}")

                st.subheader("📉 Test Set: Predicted vs Actual Prices")
                fig_pred, ax_pred = plt.subplots(figsize=(12, 5))
                dates = results["test_dates"]
                preds = results["predictions"]
                ax_pred.plot(
                    dates,
                    results["actual"],
                    label="Actual Price",
                    color="black",
                    linewidth=2,
                )
                ax_pred.plot(
                    dates,
                    preds["Naive (Today=Tomorrow)"],
                    label="Naive Baseline",
                    linestyle=":",
                )
                ax_pred.plot(
                    dates,
                    preds["Linear Regression"],
                    label="Linear Regression",
                    linestyle="--",
                )
                ax_pred.plot(
                    dates,
                    preds["Random Forest"],
                    label="Random Forest",
                    linestyle="-.",
                )
                ax_pred.plot(
                    dates,
                    preds["Stacked LSTM"],
                    label="Stacked LSTM",
                    linewidth=2,
                    color="#d62728",
                )
                ax_pred.set_title(f"{ticker} Test Set Prediction Comparison")
                ax_pred.set_ylabel("Price")
                ax_pred.grid(True, alpha=0.3)
                ax_pred.legend()
                st.pyplot(fig_pred)
                plt.close(fig_pred)

            except ValueError as exc:
                st.warning(str(exc))
            except Exception:
                st.error("Unable to complete prediction. Please check the ticker and try again.")