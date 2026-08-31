import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from model_pipeline import add_features, fetch_stock_data, train_and_evaluate_all

st.set_page_config(
    page_title="Stock Market Predictor", layout="wide", page_icon="📈"
)
st.title("📈 Stock Market Prediction using Machine Learning")
st.markdown(
    "Predict and compare closing prices using Linear Regression, Random Forest, and LSTM."
)

st.sidebar.header("User Input")
ticker = st.sidebar.text_input("Enter Stock Symbol", value="AAPL")
start_date = st.sidebar.date_input(
    "Start Date", value=pd.Timestamp("2018-01-01")
)
end_date = st.sidebar.date_input("End Date", value=pd.Timestamp.today())

if st.sidebar.button("Run Prediction"):
    with st.spinner(f"Fetching data & training models for {ticker}..."):
        try:
            raw_df = fetch_stock_data(ticker, str(start_date), str(end_date))
            processed_df = add_features(raw_df)
            st.success(
                f"Data Loaded Successfully! ({len(processed_df)} rows)"
            )

            st.subheader("📊 Raw Stock Data & Moving Averages")
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(
                    processed_df.tail(5)[
                        ['Open', 'High', 'Low', 'Close', 'Volume']
                    ]
                )

            with col2:
                fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
                ax_hist.plot(
                    processed_df.index,
                    processed_df['Close'],
                    label='Close',
                    color='#1f77b4',
                )
                if 'MA100' in processed_df.columns:
                    ax_hist.plot(
                        processed_df.index,
                        processed_df['MA100'],
                        label='MA 100',
                        color='#ff7f0e',
                    )
                if 'MA200' in processed_df.columns:
                    ax_hist.plot(
                        processed_df.index,
                        processed_df['MA200'],
                        label='MA 200',
                        color='#2ca02c',
                    )
                ax_hist.set_title(f"{ticker} Closing Price with Moving Averages")
                ax_hist.set_ylabel("Price")
                ax_hist.legend()
                ax_hist.grid(True, alpha=0.3)
                st.pyplot(fig_hist)

            results = train_and_evaluate_all(processed_df, seq_len=60)

            st.subheader("🎯 Model Evaluation Metrics")
            m1, m2, m3 = st.columns(3)
            for name, col in zip(
                ['Linear Regression', 'Random Forest', 'LSTM'], [m1, m2, m3]
            ):
                with col:
                    st.markdown(f"### {name}")
                    st.metric("RMSE", f"{results[name]['RMSE']:.2f}")
                    st.metric("MAE", f"{results[name]['MAE']:.2f}")
                    st.metric("MSE", f"{results[name]['MSE']:.2f}")

            st.subheader("📉 Test Set: Predicted vs Actual Prices")
            fig_pred, ax_pred = plt.subplots(figsize=(12, 5))
            dates = results['Test_Dates']
            ax_pred.plot(
                dates,
                results['Actual'],
                label='Actual Price',
                color='black',
                linewidth=2,
            )
            ax_pred.plot(
                dates,
                results['Linear Regression']['Predictions'],
                label='Linear Regression',
                linestyle='--',
            )
            ax_pred.plot(
                dates,
                results['Random Forest']['Predictions'],
                label='Random Forest',
                linestyle='-.',
            )
            ax_pred.plot(
                dates,
                results['LSTM']['Predictions'],
                label='LSTM Network',
                linewidth=2,
                color='#d62728',
            )
            ax_pred.set_title(f"{ticker} Prediction Comparison")
            ax_pred.grid(True, alpha=0.3)
            ax_pred.legend()
            st.pyplot(fig_pred)

        except Exception as e:
            st.error(f"Error: {str(e)}")