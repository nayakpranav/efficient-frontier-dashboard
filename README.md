# Multi-Horizon Efficient Frontier Dashboard

A browser-based Streamlit application built from the accompanying Google Colab efficient-frontier notebook.

Users enter 2–5 Yahoo Finance tickers and select horizons, covariance estimation, risk-free rates, currency treatment, allocation limits, Monte Carlo depth, bootstrap depth, rolling metrics, and walk-forward validation. The application creates an interactive dashboard and downloadable HTML, Excel, JSON, CSV and ZIP outputs.

## Quick deployment

1. Create a GitHub account.
2. Create a public repository named `efficient-frontier-dashboard`.
3. Extract `Efficient_Frontier_Streamlit_App_GitHub_Ready.zip` on your computer.
4. Upload the **contents** of the extracted folder to the repository, preserving the `.streamlit` and `notebooks` folders.
5. Sign in at `https://share.streamlit.io` with GitHub.
6. Click **Create app**.
7. Select the repository and `main` branch.
8. Set the entrypoint to `streamlit_app.py`.
9. In Advanced settings, choose Python 3.12.
10. Click **Deploy**.

Read `BEGINNER_DEPLOYMENT_GUIDE.md` for click-by-click instructions.

## Files

- `streamlit_app.py` — web interface.
- `analysis_engine.py` — calculations and exports extracted from the Colab notebook.
- `requirements.txt` — Python dependencies installed by Streamlit Community Cloud.
- `.streamlit/config.toml` — visual theme and server configuration.
- `tests/smoke_test.py` — deterministic calculation/export smoke test without internet.
- `notebooks/Efficient_Frontier_Colab_Dashboard.ipynb` — archived original notebook.

## Important data limitation

Market data are retrieved through the unofficial `yfinance` package. Yahoo Finance may rate-limit or temporarily fail. This application is suitable for private educational use and low traffic, not as a guaranteed commercial market-data service.

## Disclaimer

Historical optimisation and backtests are descriptive and are not forecasts or personalised investment advice.
