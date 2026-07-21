"""Public Streamlit interface for the multi-horizon efficient-frontier engine."""
from __future__ import annotations

import io
import json
import math
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import analysis_engine as engine

APP_TITLE = "Multi-Horizon Efficient Frontier Dashboard"
APP_SUBTITLE = (
    "Compare 2–5 Yahoo Finance securities across multiple horizons, covariance models, "
    "bootstrap uncertainty, rolling statistics, and walk-forward validation."
)

st.set_page_config(
    page_title="Efficient Frontier Dashboard",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1500px; padding-top: 1.4rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.35rem 1.5rem;
        border: 1px solid rgba(99,102,241,.22);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(37,99,235,.10), rgba(124,58,237,.08));
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0 0 .35rem 0; font-size: 2rem;}
    .hero p {margin: 0; color: #64748b; font-size: 1.03rem;}
    div[data-testid="stMetric"] {border: 1px solid rgba(148,163,184,.28); padding: .8rem; border-radius: 14px;}
    .small-note {font-size: .84rem; color: #64748b;}
    .warning-box {padding: .8rem 1rem; border-radius: 12px; background: rgba(245,158,11,.11); border: 1px solid rgba(245,158,11,.28);}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="hero"><h1>{APP_TITLE}</h1><p>{APP_SUBTITLE}</p></div>',
    unsafe_allow_html=True,
)


def parse_tickers(text: str) -> tuple[str, ...]:
    tickers = tuple(t.strip().upper() for t in text.replace(";", ",").split(",") if t.strip())
    if not 2 <= len(tickers) <= 5:
        raise ValueError("Enter between 2 and 5 tickers, separated by commas.")
    if len(set(tickers)) != len(tickers):
        raise ValueError("Each ticker must appear only once.")
    return tickers


def parse_horizon_rates(text: str, horizons: tuple[int, ...]) -> dict[int, float]:
    rates: dict[int, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            raise ValueError("Use the format 1:2.0, 3:2.5, 5:3.0")
        h, v = item.split(":", 1)
        rates[int(h.strip())] = float(v.strip()) / 100.0
    missing = [h for h in horizons if h not in rates]
    if missing:
        raise ValueError(f"Missing risk-free rates for horizons: {missing}")
    return {h: rates[h] for h in horizons}


def pct(value: Any, digits: int = 2) -> str:
    try:
        v = float(value)
        return f"{v * 100:.{digits}f}%" if math.isfinite(v) else "—"
    except Exception:
        return "—"


def number(value: Any, digits: int = 2) -> str:
    try:
        v = float(value)
        return f"{v:,.{digits}f}" if math.isfinite(v) else "—"
    except Exception:
        return "—"


def dataframe_download(df: pd.DataFrame, filename: str) -> None:
    st.download_button(
        "Download table as CSV",
        data=df.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def build_config(payload: dict[str, Any], output_dir: str) -> engine.AnalysisConfig:
    tickers: tuple[str, ...] = payload["tickers"]
    horizons: tuple[int, ...] = payload["horizons"]
    rf_mode = payload["risk_free_mode"]
    if rf_mode == "Zero":
        risk_free: float | dict[int, float] = 0.0
    elif rf_mode == "Horizon-specific":
        risk_free = parse_horizon_rates(payload["horizon_rates"], horizons)
    else:
        risk_free = payload["fixed_rf_pct"] / 100.0

    return engine.AnalysisConfig(
        tickers=tickers,
        horizons=horizons,
        risk_free_rate=risk_free,
        end_date=payload["end_date"],
        num_portfolios=payload["num_portfolios"],
        frontier_points=payload["frontier_points"],
        min_weight=payload["min_weight_pct"] / 100.0,
        max_weight=payload["max_weight_pct"] / 100.0,
        covariance_method=payload["covariance_method"],
        currency_mode=payload["currency_mode"],
        base_currency=payload["base_currency"].strip().upper() or None,
        initial_investment=payload["initial_investment"],
        bootstrap_samples=payload["bootstrap_samples"],
        bootstrap_block_size=payload["bootstrap_block_size"],
        enable_rolling=payload["enable_rolling"],
        rolling_windows=tuple(payload["rolling_windows"]),
        enable_walk_forward=payload["enable_walk_forward"],
        walk_forward_train_days=payload["walk_forward_train_days"],
        walk_forward_rebalance_days=payload["walk_forward_rebalance_days"],
        transaction_cost_bps=payload["transaction_cost_bps"],
        export_results=True,
        export_simulations=False,
        save_charts=False,
        show_charts=False,
        output_dir=output_dir,
        dashboard_monte_carlo_points=payload["dashboard_monte_carlo_points"],
        auto_download_html_in_colab=False,
    )


def collect_export_bytes(result: engine.AnalysisResult) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    mime_map = {
        "html_dashboard": "text/html",
        "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "json": "application/json",
        "package_zip": "application/zip",
    }
    for key, path_text in result.export_paths.items():
        path = Path(path_text)
        if path.is_file() and key in mime_map:
            output[key] = {"name": path.name, "mime": mime_map[key], "data": path.read_bytes()}
    return output


def execute_analysis(payload: dict[str, Any]) -> tuple[engine.AnalysisResult, dict[str, dict[str, Any]]]:
    temp_dir = tempfile.mkdtemp(prefix="efficient_frontier_")
    try:
        config = build_config(payload, temp_dir)
        validation_messages = config.validate()
        with st.status("Running analysis", expanded=True) as status:
            st.write("1/6 — Resolving Yahoo Finance metadata")
            metadata = engine.fetch_metadata(config.tickers)
            st.dataframe(metadata, use_container_width=True)

            st.write("2/6 — Downloading adjusted historical prices")
            raw_prices = engine.fetch_price_data(config)
            st.write(f"Downloaded {len(raw_prices):,} trading-date rows.")

            st.write("3/6 — Checking currencies and normalising the price basis")
            analysis_prices, fx_report, currency_warnings = engine.convert_prices_to_base(
                raw_prices, metadata, config
            )

            st.write("4/6 — Running horizons, optimisation, bootstrap, rolling metrics and walk-forward tests")
            result = engine.analyze_prices(
                analysis_prices,
                config,
                metadata=metadata,
                fx_report=fx_report,
                inherited_warnings=validation_messages + currency_warnings,
            )
            result.raw_prices = raw_prices
            result.analysis_prices = analysis_prices

            st.write("5/6 — Building the interactive HTML, Excel, JSON and ZIP exports")
            export_bytes = collect_export_bytes(result)

            st.write("6/6 — Finalising dashboard")
            status.update(label="Analysis complete", state="complete", expanded=False)
        return result, export_bytes
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


with st.sidebar:
    st.header("Comparator inputs")
    st.caption("Use exact Yahoo Finance tickers. Examples: KO, PEP, EUNL.DE, VWCE.DE, SXR8.DE.")

    with st.form("analysis_form", clear_on_submit=False):
        ticker_text = st.text_input("Tickers", value="KO, PEP", help="Enter 2–5 symbols separated by commas.")
        horizons = st.multiselect(
            "Lookback horizons (years)",
            options=[1, 2, 3, 5, 7, 10, 15, 20, 25, 30],
            default=[1, 3, 5, 10],
        )
        end_date = st.date_input("Analysis end date", value=pd.Timestamp.today().date())

        st.subheader("Risk and optimisation")
        risk_free_mode = st.radio("Risk-free-rate mode", ["Fixed", "Horizon-specific", "Zero"], horizontal=False)
        fixed_rf_pct = st.number_input("Fixed annual risk-free rate (%)", value=3.0, step=0.1, disabled=risk_free_mode != "Fixed")
        horizon_rates = st.text_input(
            "Horizon rates (%)",
            value="1:3.0, 3:3.0, 5:3.0, 10:3.0",
            disabled=risk_free_mode != "Horizon-specific",
            help="Format: 1:3.0, 3:3.0, 5:3.0",
        )
        covariance_label = st.selectbox("Covariance estimator", ["Ledoit–Wolf", "Sample"])
        max_weight_pct = st.slider("Maximum allocation per ticker (%)", min_value=20, max_value=100, value=100, step=5)
        min_weight_pct = st.slider("Minimum allocation per ticker (%)", min_value=0, max_value=20, value=0, step=1)

        st.subheader("Currency treatment")
        currency_label = st.selectbox(
            "Mixed-currency handling",
            [
                "Auto — convert when necessary",
                "Convert to one base currency",
                "Reject mixed currencies",
                "Local-currency comparison",
            ],
        )
        base_currency = st.text_input("Base currency", value="EUR", max_chars=3)

        st.subheader("Analysis depth")
        analysis_preset = st.selectbox("Preset", ["Quick", "Standard", "Full Research", "Custom"], index=1)
        preset_defaults = {
            "Quick": (5_000, 200, 40),
            "Standard": (20_000, 500, 60),
            "Full Research": (50_000, 1_000, 80),
        }
        st.caption("Quick, Standard and Full Research use fixed compute settings. Select Custom to use the three values below.")
        num_portfolios = st.number_input("Custom Monte Carlo portfolios", min_value=1_000, max_value=100_000, value=20_000, step=1_000)
        bootstrap_samples = st.number_input("Custom moving-block bootstrap samples", min_value=0, max_value=2_000, value=500, step=100)
        frontier_points = st.number_input("Custom solved frontier points", min_value=20, max_value=150, value=60, step=10)
        enable_rolling = st.checkbox("Rolling metrics", value=True)
        enable_walk_forward = st.checkbox("Walk-forward validation", value=True)

        with st.expander("Advanced settings"):
            initial_investment = st.number_input("Illustrative starting investment", min_value=100.0, value=10_000.0, step=500.0)
            transaction_cost_bps = st.number_input("Transaction cost per rebalance (basis points)", min_value=0.0, value=0.0, step=1.0)
            bootstrap_block_size = st.number_input("Bootstrap block size (days)", min_value=1, value=5, step=1)
            rolling_windows = st.multiselect("Rolling windows (trading days)", [21, 63, 126, 252, 504, 756], default=[63, 126, 252])
            walk_forward_train_days = st.number_input("Walk-forward maximum training days", min_value=126, value=756, step=63)
            walk_forward_rebalance_days = st.number_input("Walk-forward rebalance days", min_value=21, value=63, step=21)
            dashboard_monte_carlo_points = st.number_input("Monte Carlo points embedded in HTML", min_value=500, max_value=20_000, value=6_000, step=500)

        submitted = st.form_submit_button("RUN PORTFOLIO ANALYSIS", type="primary", use_container_width=True)

    st.markdown(
        '<div class="small-note">Historical results are descriptive. Yahoo Finance data may be delayed, unavailable, or rate-limited. This application is not investment advice.</div>',
        unsafe_allow_html=True,
    )

if submitted:
    try:
        parsed_tickers = parse_tickers(ticker_text)
        parsed_horizons = tuple(sorted(set(int(x) for x in horizons)))
        if not parsed_horizons:
            raise ValueError("Select at least one lookback horizon.")
        if min_weight_pct * len(parsed_tickers) > 100:
            raise ValueError("The minimum weights cannot add up to more than 100%.")
        if max_weight_pct * len(parsed_tickers) < 100:
            raise ValueError("The maximum weights are too restrictive to form a fully invested portfolio.")
        currency_map = {
            "Auto — convert when necessary": "auto",
            "Convert to one base currency": "convert",
            "Reject mixed currencies": "reject",
            "Local-currency comparison": "local",
        }
        preset_values = {
            "Quick": (5_000, 200, 40),
            "Standard": (20_000, 500, 60),
            "Full Research": (50_000, 1_000, 80),
        }
        selected_mc, selected_boot, selected_frontier = (
            preset_values[analysis_preset]
            if analysis_preset in preset_values
            else (int(num_portfolios), int(bootstrap_samples), int(frontier_points))
        )
        payload = {
            "tickers": parsed_tickers,
            "horizons": parsed_horizons,
            "end_date": str(end_date),
            "risk_free_mode": risk_free_mode,
            "fixed_rf_pct": fixed_rf_pct,
            "horizon_rates": horizon_rates,
            "covariance_method": "ledoit_wolf" if covariance_label == "Ledoit–Wolf" else "sample",
            "max_weight_pct": max_weight_pct,
            "min_weight_pct": min_weight_pct,
            "currency_mode": currency_map[currency_label],
            "base_currency": base_currency,
            "num_portfolios": int(selected_mc),
            "bootstrap_samples": int(selected_boot),
            "frontier_points": int(selected_frontier),
            "enable_rolling": bool(enable_rolling),
            "enable_walk_forward": bool(enable_walk_forward),
            "initial_investment": float(initial_investment),
            "transaction_cost_bps": float(transaction_cost_bps),
            "bootstrap_block_size": int(bootstrap_block_size),
            "rolling_windows": tuple(int(x) for x in rolling_windows) or (63, 126, 252),
            "walk_forward_train_days": int(walk_forward_train_days),
            "walk_forward_rebalance_days": int(walk_forward_rebalance_days),
            "dashboard_monte_carlo_points": int(dashboard_monte_carlo_points),
        }
        result, export_bytes = execute_analysis(payload)
        st.session_state["analysis_result"] = result
        st.session_state["export_bytes"] = export_bytes
        st.session_state["last_payload"] = payload
    except Exception as exc:
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("export_bytes", None)
        st.error(f"Analysis failed: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)

result: engine.AnalysisResult | None = st.session_state.get("analysis_result")
export_bytes: dict[str, dict[str, Any]] = st.session_state.get("export_bytes", {})

if result is None:
    st.info("Enter 2–5 Yahoo Finance tickers in the sidebar and press RUN PORTFOLIO ANALYSIS.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Stocks**\n\n`KO, PEP` or `MSFT, GOOGL, AMZN`")
    c2.markdown("**European ETFs**\n\n`EUNL.DE, VWCE.DE` or `SXR8.DE, VWCE.DE`")
    c3.markdown("**Mixed currencies**\n\nChoose Auto/Convert and set the desired base currency.")
    st.stop()

valid_scenarios = [s for s in result.scenarios.values() if s.valid]
verdict = engine._build_executive_verdict(result)

st.subheader(verdict.get("headline", "Analysis complete"))
st.write(verdict.get("detail", result.dominance_assessment))

metric_cols = st.columns(4)
metric_cols[0].metric("Securities", len(result.config.tickers))
metric_cols[1].metric("Requested horizons", len(result.config.horizons))
metric_cols[2].metric("Valid horizons", len(valid_scenarios))
metric_cols[3].metric("Recorded warnings", len(result.warnings))

if result.warnings:
    with st.expander(f"Warnings and limitations ({len(result.warnings)})"):
        for warning in dict.fromkeys(map(str, result.warnings)):
            st.warning(warning)

TAB_LABELS = [
    "Executive summary",
    "Asset metrics",
    "Efficient frontier",
    "Bootstrap",
    "Rolling metrics",
    "Walk-forward",
    "Data quality",
    "HTML & downloads",
]

# Streamlit widgets trigger a full script rerun. A session-state-backed navigation
# control preserves the selected dashboard section during those reruns, unlike
# untracked st.tabs in older Streamlit releases.
active_section = st.radio(
    "Dashboard section",
    TAB_LABELS,
    horizontal=True,
    key="active_dashboard_section",
    label_visibility="collapsed",
)

if active_section == "Executive summary":
    st.markdown("### Interpretation")
    for line in result.interpretation:
        st.write(f"• {line}")
    st.markdown("### Cross-horizon portfolio weights")
    if not result.optimized_weights.empty:
        weights = result.optimized_weights.reset_index()
        horizon_column = weights.columns[0]
        weight_columns = [column for column in weights.columns if column != horizon_column]
        weight_formatters = {column: "{:.2%}" for column in weight_columns}
        st.dataframe(weights.style.format(weight_formatters), use_container_width=True)
        melted = weights.melt(id_vars=horizon_column, var_name="Ticker", value_name="Weight")
        fig = px.bar(
            melted,
            x=horizon_column,
            y="Weight",
            color="Ticker",
            barmode="stack",
            title="Optimised maximum-Sharpe weights by horizon",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Horizon wins")
    st.dataframe(result.horizon_wins, use_container_width=True)

elif active_section == "Asset metrics":
    if result.asset_metrics_long.empty:
        st.info("No valid asset metric table was produced.")
    else:
        display_metrics = result.asset_metrics_long.copy()
        st.dataframe(display_metrics, use_container_width=True, height=480)
        metric_options = [
            column
            for column in [
                "CAGR",
                "Annualized Volatility",
                "Sharpe Ratio",
                "Sortino Ratio",
                "Maximum Drawdown",
            ]
            if column in display_metrics.columns
        ]
        selected_metric = st.selectbox("Chart metric", metric_options, key="metric_chart")
        fig = px.line(
            display_metrics,
            x="Horizon (Years)",
            y=selected_metric,
            color="Ticker",
            markers=True,
            title=f"{selected_metric} across horizons",
        )
        if selected_metric in {"CAGR", "Annualized Volatility", "Maximum Drawdown"}:
            fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig, use_container_width=True)

elif active_section == "Efficient frontier":
    horizon_options = [scenario.horizon_years for scenario in valid_scenarios]
    if not horizon_options:
        st.info("No efficient frontier is available.")
    else:
        horizon = st.selectbox("Horizon", horizon_options, key="frontier_horizon")
        scenario = result.scenarios[horizon]
        mc = scenario.monte_carlo.copy()
        frontier = scenario.frontier.copy()
        fig = go.Figure()

        if not mc.empty:
            display_points = int(getattr(result.config, "dashboard_monte_carlo_points", 6000))
            sample = (
                mc.sample(min(len(mc), display_points), random_state=42)
                if len(mc) > display_points
                else mc
            )
            risk_column = "Portfolio Risk" if "Portfolio Risk" in sample.columns else "Risk"
            return_column = "Portfolio Return" if "Portfolio Return" in sample.columns else "Return"
            required_columns = {risk_column, return_column, "Sharpe Ratio"}
            missing_columns = required_columns.difference(sample.columns)
            if missing_columns:
                st.warning(
                    "The Monte Carlo table is missing required plotting columns: "
                    + ", ".join(sorted(missing_columns))
                )
            else:
                fig.add_trace(
                    go.Scattergl(
                        x=sample[risk_column],
                        y=sample[return_column],
                        mode="markers",
                        marker=dict(
                            size=4,
                            color=sample["Sharpe Ratio"],
                            colorscale="Viridis",
                            showscale=True,
                            colorbar=dict(
                                title=dict(text="Sharpe", side="top"),
                                x=1.02,
                                xanchor="left",
                                y=0.5,
                                yanchor="middle",
                                len=0.78,
                                thickness=16,
                                outlinewidth=0,
                            ),
                        ),
                        name="Monte Carlo portfolios",
                        customdata=np.asarray(sample["Sharpe Ratio"]).reshape(-1, 1),
                        hovertemplate=(
                            "Risk %{x:.2%}<br>"
                            "Return %{y:.2%}<br>"
                            "Sharpe %{customdata[0]:.3f}"
                            "<extra></extra>"
                        ),
                    )
                )

        if not frontier.empty:
            fig.add_trace(
                go.Scatter(
                    x=frontier["Risk"],
                    y=frontier["Return"],
                    mode="lines",
                    line=dict(width=4),
                    name="Solved frontier",
                )
            )

        for name, portfolio, symbol in [
            ("Max Sharpe", scenario.optimized_max_sharpe, "star"),
            ("Minimum variance", scenario.optimized_min_variance, "diamond"),
        ]:
            if portfolio.get("Success"):
                fig.add_trace(
                    go.Scatter(
                        x=[portfolio["Risk"]],
                        y=[portfolio["Return"]],
                        mode="markers",
                        marker=dict(size=16, symbol=symbol),
                        name=name,
                    )
                )

        fig.update_layout(
            title=f"{horizon}-year efficient frontier",
            xaxis_title="Annualised volatility",
            yaxis_title="Annualised expected return",
            height=700,
            margin=dict(l=75, r=145, t=85, b=125),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(255,255,255,0.75)",
            ),
        )
        fig.update_xaxes(tickformat=".1%")
        fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Selected portfolios")
        selected_portfolios = result.optimized_portfolios[
            result.optimized_portfolios["Horizon (Years)"] == horizon
        ]
        st.dataframe(selected_portfolios, use_container_width=True)
        st.markdown("#### Covariance and correlation")
        c1, c2 = st.columns(2)
        c1.dataframe(scenario.covariance, use_container_width=True)
        c2.dataframe(scenario.correlation, use_container_width=True)

elif active_section == "Bootstrap":
    if not valid_scenarios:
        st.info("No bootstrap result is available.")
    else:
        horizon = st.selectbox(
            "Horizon",
            [scenario.horizon_years for scenario in valid_scenarios],
            key="bootstrap_horizon",
        )
        scenario = result.scenarios[horizon]
        st.markdown("#### Asset-level bootstrap summary")
        st.dataframe(scenario.bootstrap_summary, use_container_width=True)
        st.markdown("#### Pairwise bootstrap comparison")
        st.dataframe(scenario.pairwise_bootstrap, use_container_width=True)

elif active_section == "Rolling metrics":
    rolling_choices = [
        (scenario.horizon_years, key)
        for scenario in valid_scenarios
        for key in scenario.rolling_metrics.keys()
    ]
    if not rolling_choices:
        st.info("No rolling metrics were produced for the available histories.")
    else:
        labels = [f"{horizon}Y — {key}" for horizon, key in rolling_choices]
        choice = st.selectbox("Rolling table", labels, key="rolling_table")
        horizon, key = rolling_choices[labels.index(choice)]
        frame = result.scenarios[horizon].rolling_metrics[key]
        st.dataframe(frame.tail(500), use_container_width=True, height=450)
        if isinstance(frame, pd.DataFrame) and not frame.empty and not isinstance(frame.index, pd.MultiIndex):
            fig = px.line(
                frame.reset_index(),
                x=frame.index.name or "Date",
                y=list(frame.columns),
                title=choice,
            )
            st.plotly_chart(fig, use_container_width=True)

elif active_section == "Walk-forward":
    successful = [
        scenario
        for scenario in valid_scenarios
        if scenario.walk_forward and scenario.walk_forward.get("Success")
    ]
    if not successful:
        st.info("No walk-forward test succeeded for the selected histories.")
    else:
        horizon = st.selectbox(
            "Horizon",
            [scenario.horizon_years for scenario in successful],
            key="walk_horizon",
        )
        wf = result.scenarios[horizon].walk_forward
        st.dataframe(wf["Summary"], use_container_width=True)
        wealth = wf["Wealth"].reset_index()
        fig = px.line(
            wealth,
            x=wealth.columns[0],
            y=list(wf["Wealth"].columns),
            title=f"{horizon}-year out-of-sample walk-forward wealth",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Rebalance weights")

        weights_display = wf["Weights"].copy()
        percent_formatters: dict[str, str] = {}
        for column in weights_display.columns:
            if pd.api.types.is_numeric_dtype(weights_display[column]):
                weights_display[column] = weights_display[column].mask(
                    weights_display[column].abs() < 1e-10,
                    0.0,
                )
                if column == "Turnover" or column in result.config.tickers:
                    percent_formatters[column] = "{:.2%}"

        if percent_formatters:
            st.dataframe(
                weights_display.style.format(percent_formatters),
                use_container_width=True,
            )
        else:
            st.dataframe(weights_display, use_container_width=True)
        st.caption(
            "The first 100% turnover entry represents initial portfolio deployment. "
            "Numerical residues below 1e-10 are displayed as 0.00%."
        )

elif active_section == "Data quality":
    st.markdown("### Resolved metadata")
    st.dataframe(result.metadata, use_container_width=True)
    st.markdown("### Data quality")
    st.dataframe(result.data_quality, use_container_width=True)
    if not result.fx_report.empty:
        st.markdown("### Currency conversion report")
        st.dataframe(result.fx_report, use_container_width=True)
    st.markdown("### Scenario coverage")
    st.dataframe(result.scenario_status, use_container_width=True)

elif active_section == "HTML & downloads":
    st.markdown("### Interactive HTML dashboard")
    html_item = export_bytes.get("html_dashboard")
    if html_item:
        html_text = html_item["data"].decode("utf-8", errors="replace")
        with st.expander("Open the full HTML dashboard inside this page"):
            components.html(html_text, height=1100, scrolling=True)
    st.markdown("### Downloads")
    if not export_bytes:
        st.warning("The export files were not retained. Rerun the analysis.")
    else:
        cols = st.columns(min(4, len(export_bytes)))
        labels = {
            "html_dashboard": "Download HTML dashboard",
            "excel": "Download Excel workbook",
            "json": "Download JSON summary",
            "package_zip": "Download complete ZIP",
        }
        for idx, (key, item) in enumerate(export_bytes.items()):
            with cols[idx % len(cols)]:
                st.download_button(
                    labels.get(key, f"Download {key}"),
                    data=item["data"],
                    file_name=item["name"],
                    mime=item["mime"],
                    use_container_width=True,
                )
