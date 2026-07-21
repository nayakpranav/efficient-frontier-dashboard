"""Robust multi-horizon efficient-frontier comparator.

Designed for Google Colab, Jupyter, and ordinary Python execution.
Historical results are descriptive, not forecasts or investment advice.
"""
from __future__ import annotations

import html
import json
import math
import re
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

TRADING_DAYS = 252
EPS = 1e-12
_METADATA_CACHE: dict[str, dict[str, Any]] = {}


@dataclass
class AnalysisConfig:
    """Configuration for data retrieval, statistics, optimization, and output."""

    tickers: Sequence[str]
    horizons: Sequence[int] = (1, 3, 5, 10)
    risk_free_rate: float | Mapping[int, float] = 0.0
    end_date: str | pd.Timestamp | None = None
    num_portfolios: int = 20_000
    frontier_points: int = 60
    random_seed: int = 42
    min_weight: float = 0.0
    max_weight: float = 1.0
    min_observations: int = 60
    min_coverage_ratio: float = 0.80
    complete_coverage_ratio: float = 0.95
    covariance_method: str = "sample"  # sample | ledoit_wolf
    covariance_ridge: float = 1e-10
    currency_mode: str = "reject"  # reject | convert | local | auto
    base_currency: str | None = None
    fx_fill_limit: int = 5
    initial_investment: float = 10_000.0
    var_confidence: float = 0.95
    bootstrap_samples: int = 500
    bootstrap_block_size: int = 5
    confidence_level: float = 0.95
    enable_rolling: bool = True
    rolling_windows: Sequence[int] = (63, 126, 252)
    enable_walk_forward: bool = True
    walk_forward_train_days: int = 756
    walk_forward_rebalance_days: int = 63
    transaction_cost_bps: float = 0.0
    yfinance_repair: bool = False
    download_retries: int = 3
    download_timeout: int = 30
    export_results: bool = False
    export_simulations: bool = False
    save_charts: bool = False
    show_charts: bool = False
    output_dir: str = "efficient_frontier_output"
    dashboard_monte_carlo_points: int = 6_000
    auto_download_html_in_colab: bool = True

    def normalized(self) -> "AnalysisConfig":
        tickers = tuple(str(t).strip().upper() for t in self.tickers if str(t).strip())
        horizons = tuple(sorted({int(h) for h in self.horizons}))
        rolling_windows = tuple(sorted({int(w) for w in self.rolling_windows}))
        base_currency = self.base_currency.upper().strip() if self.base_currency else None
        return AnalysisConfig(
            **{
                **asdict(self),
                "tickers": tickers,
                "horizons": horizons,
                "rolling_windows": rolling_windows,
                "base_currency": base_currency,
            }
        )

    def validate(self) -> list[str]:
        cfg = self.normalized()
        messages: list[str] = []
        if len(cfg.tickers) < 2:
            raise ValueError("At least two non-empty tickers are required.")
        if len(cfg.tickers) > 5:
            raise ValueError("This comparator supports at most five tickers per run.")
        duplicates = sorted({t for t in cfg.tickers if cfg.tickers.count(t) > 1})
        if duplicates:
            raise ValueError(f"Duplicate tickers are not allowed: {', '.join(duplicates)}")
        if not cfg.horizons or any(h <= 0 for h in cfg.horizons):
            raise ValueError("All lookback horizons must be positive integers.")
        if cfg.num_portfolios < 1:
            raise ValueError("num_portfolios must be at least 1.")
        if cfg.num_portfolios < 1_000:
            messages.append("Monte Carlo count is below 1,000; random optimum estimates may be unstable.")
        if cfg.frontier_points < 2:
            raise ValueError("frontier_points must be at least 2.")
        if not (-1.0 < cfg.min_weight <= cfg.max_weight):
            raise ValueError("Weight bounds are invalid.")
        n = len(cfg.tickers)
        if n * cfg.min_weight > 1.0 + 1e-10 or n * cfg.max_weight < 1.0 - 1e-10:
            raise ValueError("Weight bounds cannot produce a fully invested portfolio.")
        if not (0 < cfg.min_coverage_ratio <= cfg.complete_coverage_ratio <= 1):
            raise ValueError("Coverage ratios must satisfy 0 < min <= complete <= 1.")
        if cfg.min_observations < 2:
            raise ValueError("min_observations must be at least 2.")
        if cfg.covariance_method not in {"sample", "ledoit_wolf"}:
            raise ValueError("covariance_method must be 'sample' or 'ledoit_wolf'.")
        if cfg.currency_mode not in {"reject", "convert", "local", "auto"}:
            raise ValueError("currency_mode must be reject, convert, local, or auto.")
        if cfg.currency_mode == "convert" and not cfg.base_currency:
            raise ValueError("base_currency is required when currency_mode='convert'.")
        if not (0.5 < cfg.var_confidence < 1.0):
            raise ValueError("var_confidence must be between 0.5 and 1.")
        if not (0.5 < cfg.confidence_level < 1.0):
            raise ValueError("confidence_level must be between 0.5 and 1.")
        if cfg.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples cannot be negative.")
        if cfg.bootstrap_block_size < 1:
            raise ValueError("bootstrap_block_size must be at least 1.")
        if cfg.dashboard_monte_carlo_points < 500:
            raise ValueError("dashboard_monte_carlo_points must be at least 500.")
        for rate in _all_risk_free_rates(cfg.risk_free_rate):
            if not (-1.0 < rate <= 1.0):
                raise ValueError("Risk-free rates must be decimals greater than -1 and no more than 1.")
        if cfg.initial_investment <= 0:
            raise ValueError("initial_investment must be positive.")
        if cfg.fx_fill_limit < 0:
            raise ValueError("fx_fill_limit cannot be negative.")
        if any(w < 2 for w in cfg.rolling_windows):
            raise ValueError("Rolling windows must be at least 2 observations.")
        return messages


@dataclass
class ScenarioResult:
    horizon_years: int
    status: str
    requested_start: pd.Timestamp
    requested_end: pd.Timestamp
    actual_start: pd.Timestamp | None
    actual_end: pd.Timestamp | None
    coverage_ratio: float
    observations: int
    coverage_report: pd.DataFrame
    prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    returns: pd.DataFrame = field(default_factory=pd.DataFrame)
    asset_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    wealth: pd.DataFrame = field(default_factory=pd.DataFrame)
    drawdowns: pd.DataFrame = field(default_factory=pd.DataFrame)
    covariance: pd.DataFrame = field(default_factory=pd.DataFrame)
    correlation: pd.DataFrame = field(default_factory=pd.DataFrame)
    covariance_diagnostics: dict[str, Any] = field(default_factory=dict)
    monte_carlo: pd.DataFrame = field(default_factory=pd.DataFrame)
    monte_carlo_max_sharpe: dict[str, Any] = field(default_factory=dict)
    monte_carlo_min_volatility: dict[str, Any] = field(default_factory=dict)
    optimized_max_sharpe: dict[str, Any] = field(default_factory=dict)
    optimized_min_variance: dict[str, Any] = field(default_factory=dict)
    frontier: pd.DataFrame = field(default_factory=pd.DataFrame)
    bootstrap_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    pairwise_bootstrap: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_metrics: dict[str, pd.DataFrame] = field(default_factory=dict)
    walk_forward: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.status in {"Complete", "Partially available"} and not self.prices.empty


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    metadata: pd.DataFrame
    raw_prices: pd.DataFrame
    analysis_prices: pd.DataFrame
    data_quality: pd.DataFrame
    fx_report: pd.DataFrame
    scenarios: dict[int, ScenarioResult]
    asset_metrics_long: pd.DataFrame
    scenario_status: pd.DataFrame
    ranking_matrix: pd.DataFrame
    horizon_wins: pd.DataFrame
    optimized_weights: pd.DataFrame
    weight_stability: pd.DataFrame
    optimized_portfolios: pd.DataFrame
    dominance_assessment: str
    interpretation: list[str]
    warnings: list[str] = field(default_factory=list)
    export_paths: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Validation and input helpers
# ---------------------------------------------------------------------------

def _all_risk_free_rates(rate: float | Mapping[int, float]) -> list[float]:
    if isinstance(rate, Mapping):
        return [float(v) for v in rate.values()]
    return [float(rate)]


def risk_free_rate_for_horizon(rate: float | Mapping[int, float], horizon: int) -> float:
    if isinstance(rate, Mapping):
        if horizon not in rate:
            raise KeyError(f"No risk-free rate supplied for {horizon}-year horizon.")
        return float(rate[horizon])
    return float(rate)


def parse_horizons(text: str, default: Sequence[int] = (1, 3, 5, 10)) -> tuple[int, ...]:
    """Parse a comma-separated horizon list, sort it, and remove duplicates."""
    cleaned = text.strip()
    if not cleaned:
        return tuple(sorted(set(int(x) for x in default)))
    try:
        values = [int(piece.strip()) for piece in cleaned.split(",") if piece.strip()]
    except ValueError as exc:
        raise ValueError("Horizons must be comma-separated positive integers.") from exc
    values = sorted(set(values))
    if not values or any(v <= 0 for v in values):
        raise ValueError("Horizons must be positive integers.")
    return tuple(values)


# ---------------------------------------------------------------------------
# Data retrieval and currency normalization
# ---------------------------------------------------------------------------

def fetch_metadata(tickers: Sequence[str]) -> pd.DataFrame:
    """Fetch metadata once per ticker with robust fallbacks and an in-memory cache."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance before live data retrieval: pip install yfinance") from exc

    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        normalized_ticker = str(ticker).upper().strip()
        cached = _METADATA_CACHE.get(normalized_ticker)
        if cached is not None:
            rows.append(dict(cached))
            continue
        name = normalized_ticker
        currency: str | None = None
        quote_type: str | None = None
        error: str | None = None
        obj = yf.Ticker(normalized_ticker)
        try:
            fast = obj.fast_info
            currency = _safe_mapping_value(fast, "currency")
        except Exception as exc:  # metadata is optional
            error = f"fast_info: {type(exc).__name__}"
        try:
            info = obj.info or {}
            name = info.get("shortName") or info.get("longName") or name
            currency = currency or info.get("currency") or info.get("financialCurrency")
            quote_type = info.get("quoteType")
        except Exception as exc:  # metadata is optional
            suffix = f"info: {type(exc).__name__}"
            error = f"{error}; {suffix}" if error else suffix
        row = {
            "Ticker": normalized_ticker,
            "Name": name,
            "Currency": str(currency).upper() if currency else None,
            "Quote Type": quote_type,
            "Metadata Error": error,
        }
        _METADATA_CACHE[normalized_ticker] = dict(row)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Ticker")


def _safe_mapping_value(obj: Any, key: str) -> Any:
    try:
        return obj.get(key)
    except Exception:
        try:
            return obj[key]
        except Exception:
            return None


def _extract_close(downloaded: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    if downloaded is None or downloaded.empty:
        return pd.DataFrame(columns=list(tickers), dtype=float)

    if isinstance(downloaded.columns, pd.MultiIndex):
        level0 = set(map(str, downloaded.columns.get_level_values(0)))
        level1 = set(map(str, downloaded.columns.get_level_values(1)))
        if "Close" in level0:
            close = downloaded.xs("Close", axis=1, level=0, drop_level=True)
        elif "Close" in level1:
            close = downloaded.xs("Close", axis=1, level=1, drop_level=True)
        elif "Adj Close" in level0:
            close = downloaded.xs("Adj Close", axis=1, level=0, drop_level=True)
        elif "Adj Close" in level1:
            close = downloaded.xs("Adj Close", axis=1, level=1, drop_level=True)
        else:
            raise KeyError("Downloaded data contain neither Close nor Adj Close.")
    else:
        if "Close" in downloaded.columns:
            series = downloaded["Close"]
        elif "Adj Close" in downloaded.columns:
            series = downloaded["Adj Close"]
        elif len(tickers) == 1 and downloaded.shape[1] == 1:
            series = downloaded.iloc[:, 0]
        else:
            raise KeyError("Downloaded data contain neither Close nor Adj Close.")
        close = series.to_frame(name=tickers[0])

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close.columns = [str(c).upper() for c in close.columns]
    for ticker in tickers:
        if ticker not in close.columns:
            close[ticker] = np.nan
    close = close.loc[:, list(tickers)]
    close.index = pd.to_datetime(close.index)
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_localize(None)
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close = close.apply(pd.to_numeric, errors="coerce")
    return close.dropna(how="all")


def fetch_price_data(config: AnalysisConfig) -> pd.DataFrame:
    """Download the longest adjusted-price history once for all requested assets."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance before live data retrieval: pip install yfinance") from exc

    cfg = config.normalized()
    end = _resolve_end_date(cfg.end_date)
    start = end - pd.DateOffset(years=max(cfg.horizons)) - pd.Timedelta(days=10)
    request_end = end + pd.Timedelta(days=1)  # yfinance end is exclusive

    last_error: Exception | None = None
    for attempt in range(cfg.download_retries):
        try:
            kwargs = dict(
                tickers=list(cfg.tickers),
                start=start.to_pydatetime(),
                end=request_end.to_pydatetime(),
                interval="1d",
                auto_adjust=True,
                actions=False,
                repair=cfg.yfinance_repair,
                keepna=True,
                group_by="column",
                progress=False,
                threads=True,
                timeout=cfg.download_timeout,
            )
            try:
                raw = yf.download(**kwargs, multi_level_index=True)
            except TypeError:
                raw = yf.download(**kwargs)
            prices = _extract_close(raw, cfg.tickers)
            if not prices.empty:
                return prices.loc[prices.index <= end]
            last_error = RuntimeError("yfinance returned an empty price table.")
        except Exception as exc:
            last_error = exc
        if attempt + 1 < cfg.download_retries:
            time.sleep(2**attempt)
    raise RuntimeError(f"Price download failed after {cfg.download_retries} attempts: {last_error}")


def _resolve_end_date(value: str | pd.Timestamp | None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp.today().normalize()
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def build_data_quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_rows = len(prices)
    for ticker in prices.columns:
        valid = prices[ticker].dropna()
        rows.append(
            {
                "Ticker": ticker,
                "First Valid Date": valid.index.min() if not valid.empty else pd.NaT,
                "Last Valid Date": valid.index.max() if not valid.empty else pd.NaT,
                "Valid Observations": len(valid),
                "Missing Observations": int(prices[ticker].isna().sum()),
                "Missing (%)": float(prices[ticker].isna().mean() * 100) if total_rows else np.nan,
                "Constant Price": bool(valid.nunique() <= 1) if not valid.empty else False,
            }
        )
    return pd.DataFrame(rows).set_index("Ticker")


def _normalize_currency_unit(currency: str | None) -> tuple[str | None, float]:
    if currency is None or pd.isna(currency):
        return None, 1.0
    value = str(currency).strip()
    unit_map = {
        "GBP": ("GBP", 1.0),
        "GBX": ("GBP", 0.01),
        "GBPENCE": ("GBP", 0.01),
        "ZAC": ("ZAR", 0.01),
        "ILA": ("ILS", 0.01),
    }
    return unit_map.get(value.upper(), (value.upper(), 1.0))


def _fx_candidates(source: str, target: str) -> tuple[str, str]:
    return f"{source}{target}=X", f"{target}{source}=X"


def fetch_fx_data(
    source_currencies: Iterable[str],
    base_currency: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Download direct and inverse FX candidates in one batch."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance before live FX retrieval: pip install yfinance") from exc

    pairs: list[str] = []
    for source in sorted(set(source_currencies)):
        if source != base_currency:
            pairs.extend(_fx_candidates(source, base_currency))
    pairs = sorted(set(pairs))
    if not pairs:
        return pd.DataFrame(index=pd.DatetimeIndex([]))

    kwargs = dict(
        tickers=pairs,
        start=(start - pd.Timedelta(days=10)).to_pydatetime(),
        end=(end + pd.Timedelta(days=1)).to_pydatetime(),
        interval="1d",
        auto_adjust=True,
        actions=False,
        repair=config.yfinance_repair,
        keepna=True,
        group_by="column",
        progress=False,
        threads=True,
        timeout=config.download_timeout,
    )
    last_error: Exception | None = None
    for attempt in range(config.download_retries):
        try:
            try:
                raw = yf.download(**kwargs, multi_level_index=True)
            except TypeError:
                raw = yf.download(**kwargs)
            result = _extract_close(raw, pairs)
            if not result.empty:
                return result
            last_error = RuntimeError("FX download returned no observations.")
        except Exception as exc:
            last_error = exc
        if attempt + 1 < config.download_retries:
            time.sleep(2**attempt)
    raise RuntimeError(f"FX download failed: {last_error}")


def convert_prices_to_base(
    prices: pd.DataFrame,
    metadata: pd.DataFrame,
    config: AnalysisConfig,
    fx_prices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Convert quoted prices to one base currency using historical FX rates."""
    cfg = config.normalized()
    warnings_list: list[str] = []
    currency_details: dict[str, tuple[str | None, float]] = {}
    for ticker in cfg.tickers:
        raw_currency = metadata.loc[ticker, "Currency"] if ticker in metadata.index else None
        currency_details[ticker] = _normalize_currency_unit(raw_currency)

    normalized = {c for c, _ in currency_details.values() if c}
    missing = [t for t, (c, _) in currency_details.items() if c is None]
    mode = cfg.currency_mode
    if mode == "auto":
        # Auto means: convert whenever the selected base currency differs from
        # any known listing currency; otherwise no FX conversion is needed.
        requested_base = cfg.base_currency.upper() if cfg.base_currency else None
        mode = "convert" if requested_base and any(c != requested_base for c in normalized) else "reject"

    if missing and len(normalized) > 1 and mode in {"reject", "convert"}:
        raise ValueError(f"Trading currency could not be determined for: {', '.join(missing)}")

    needs_same_currency_fx = bool(
        mode == "convert"
        and cfg.base_currency
        and normalized
        and any(c != cfg.base_currency.upper() for c in normalized)
    )
    if len(normalized) <= 1 and not needs_same_currency_fx:
        base = cfg.base_currency or (next(iter(normalized)) if normalized else "UNKNOWN")
        converted = prices.copy()
        rows = []
        for ticker, (currency, scale) in currency_details.items():
            converted[ticker] = converted[ticker] * scale
            rows.append(
                {
                    "Ticker": ticker,
                    "Original Currency": metadata.loc[ticker, "Currency"] if ticker in metadata.index else None,
                    "Normalized Currency": currency,
                    "Base Currency": base,
                    "FX Pair": None,
                    "Conversion": f"price × {scale:g}" if scale != 1 else "None required",
                    "FX Coverage (%)": 100.0,
                }
            )
        return converted, pd.DataFrame(rows).set_index("Ticker"), warnings_list

    if mode == "reject":
        details = ", ".join(f"{t}={c or 'unknown'}" for t, (c, _) in currency_details.items())
        raise ValueError(
            "Mixed trading currencies detected. Select currency_mode='convert' with a base_currency "
            f"or explicitly select currency_mode='local'. Details: {details}"
        )

    if mode == "local":
        warnings_list.append(
            "Mixed-currency local-return mode ignores historical FX movements; portfolio-level results are not base-currency returns."
        )
        converted = prices.copy()
        rows = []
        for ticker, (currency, scale) in currency_details.items():
            converted[ticker] = converted[ticker] * scale
            rows.append(
                {
                    "Ticker": ticker,
                    "Original Currency": metadata.loc[ticker, "Currency"] if ticker in metadata.index else None,
                    "Normalized Currency": currency,
                    "Base Currency": "LOCAL (not converted)",
                    "FX Pair": None,
                    "Conversion": f"local price × {scale:g}",
                    "FX Coverage (%)": np.nan,
                }
            )
        return converted, pd.DataFrame(rows).set_index("Ticker"), warnings_list

    if mode != "convert" or not cfg.base_currency:
        raise ValueError("Mixed-currency analysis requires a valid currency mode and base currency.")

    base = cfg.base_currency.upper()
    source_set = {c for c, _ in currency_details.values() if c and c != base}
    if fx_prices is None:
        fx_prices = fetch_fx_data(source_set, base, prices.index.min(), prices.index.max(), cfg)

    converted = prices.copy()
    rows = []
    for ticker, (source, scale) in currency_details.items():
        if source is None:
            raise ValueError(f"Cannot convert {ticker}: currency is unknown.")
        original_currency = metadata.loc[ticker, "Currency"] if ticker in metadata.index else None
        if source == base:
            converted[ticker] = converted[ticker] * scale
            rows.append(
                {
                    "Ticker": ticker,
                    "Original Currency": original_currency,
                    "Normalized Currency": source,
                    "Base Currency": base,
                    "FX Pair": None,
                    "Conversion": f"price × {scale:g}",
                    "FX Coverage (%)": 100.0,
                }
            )
            continue

        direct, inverse = _fx_candidates(source, base)
        selected: pd.Series | None = None
        operation = ""
        selected_pair = ""
        if direct in fx_prices.columns and fx_prices[direct].notna().any():
            selected = fx_prices[direct]
            operation = f"price × {scale:g} × FX"
            selected_pair = direct
        elif inverse in fx_prices.columns and fx_prices[inverse].notna().any():
            selected = fx_prices[inverse]
            operation = f"price × {scale:g} ÷ FX"
            selected_pair = inverse
        if selected is None:
            raise ValueError(f"No usable FX history found for {source} to {base}.")

        union_index = prices.index.union(selected.index).sort_values()
        aligned_fx = selected.reindex(union_index).ffill(limit=cfg.fx_fill_limit).reindex(prices.index)
        if selected_pair == direct:
            converted[ticker] = converted[ticker] * scale * aligned_fx
        else:
            converted[ticker] = converted[ticker] * scale / aligned_fx.replace(0, np.nan)
        rows.append(
            {
                "Ticker": ticker,
                "Original Currency": original_currency,
                "Normalized Currency": source,
                "Base Currency": base,
                "FX Pair": selected_pair,
                "Conversion": operation,
                "FX Coverage (%)": float(aligned_fx.notna().mean() * 100),
            }
        )

    return converted, pd.DataFrame(rows).set_index("Ticker"), warnings_list


# ---------------------------------------------------------------------------
# Scenario preparation and asset statistics
# ---------------------------------------------------------------------------

def prepare_scenario(
    prices: pd.DataFrame,
    horizon: int,
    end_date: pd.Timestamp,
    config: AnalysisConfig,
) -> tuple[str, pd.Timestamp, pd.Timestamp | None, pd.Timestamp | None, float, pd.DataFrame, pd.DataFrame]:
    requested_start = end_date - pd.DateOffset(years=horizon)
    window = prices.loc[(prices.index >= requested_start) & (prices.index <= end_date)].copy()
    rows = []
    for ticker in prices.columns:
        series = window[ticker].dropna() if ticker in window else pd.Series(dtype=float)
        rows.append(
            {
                "Ticker": ticker,
                "Requested Start": requested_start,
                "Requested End": end_date,
                "First Valid Date": series.index.min() if not series.empty else pd.NaT,
                "Last Valid Date": series.index.max() if not series.empty else pd.NaT,
                "Valid Observations": len(series),
                "Missing (%)": float(window[ticker].isna().mean() * 100) if len(window) else 100.0,
            }
        )
    coverage_report = pd.DataFrame(rows).set_index("Ticker")
    common = window.dropna(how="any")
    if common.empty:
        return "Skipped—insufficient common history", requested_start, None, None, 0.0, coverage_report, common

    actual_start = common.index.min()
    actual_end = common.index.max()
    requested_days = max((end_date - requested_start).days, 1)
    actual_days = max((actual_end - actual_start).days, 0)
    coverage_ratio = min(actual_days / requested_days, 1.0)
    if len(common) < config.min_observations or coverage_ratio < config.min_coverage_ratio:
        status = "Skipped—insufficient common history"
    elif coverage_ratio >= config.complete_coverage_ratio:
        status = "Complete"
    else:
        status = "Partially available"
    return status, requested_start, actual_start, actual_end, coverage_ratio, coverage_report, common


def calculate_asset_metrics(
    prices: pd.DataFrame,
    risk_free_rate: float,
    initial_investment: float,
    var_confidence: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    wealth = prices.divide(prices.iloc[0]).multiply(initial_investment)
    normalized = prices.divide(prices.iloc[0])
    drawdowns = normalized.divide(normalized.cummax()).subtract(1.0)
    elapsed_years = max((prices.index[-1] - prices.index[0]).days / 365.2425, 1 / 365.2425)
    alpha = 1.0 - var_confidence
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS) - 1.0

    rows: list[dict[str, Any]] = []
    for ticker in prices.columns:
        r = returns[ticker].dropna()
        start_price = float(prices[ticker].iloc[0])
        end_price = float(prices[ticker].iloc[-1])
        cumulative = end_price / start_price - 1.0
        cagr = (end_price / start_price) ** (1.0 / elapsed_years) - 1.0
        arithmetic = float(r.mean() * TRADING_DAYS)
        volatility = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))
        sharpe = _safe_ratio(arithmetic - risk_free_rate, volatility)
        excess_daily = r - rf_daily
        downside = np.minimum(excess_daily.to_numpy(), 0.0)
        downside_deviation = float(np.sqrt(np.mean(downside**2) * TRADING_DAYS))
        sortino = _safe_ratio(arithmetic - risk_free_rate, downside_deviation)
        max_drawdown = float(drawdowns[ticker].min())
        calmar = _safe_ratio(cagr, abs(max_drawdown))
        quantile = float(r.quantile(alpha))
        tail = r[r <= quantile]
        var_loss = -quantile
        cvar_loss = -float(tail.mean()) if not tail.empty else np.nan
        rows.append(
            {
                "Ticker": ticker,
                "Actual Start": prices.index[0],
                "Actual End": prices.index[-1],
                "Observations": len(prices),
                "Starting Adjusted Price": start_price,
                "Ending Adjusted Price": end_price,
                "Cumulative Return": cumulative,
                "CAGR": cagr,
                "Arithmetic Annualized Return": arithmetic,
                "Annualized Volatility": volatility,
                "Sharpe Ratio": sharpe,
                "Downside Deviation": downside_deviation,
                "Sortino Ratio": sortino,
                "Maximum Drawdown": max_drawdown,
                "Calmar Ratio": calmar,
                "Best Daily Return": float(r.max()),
                "Worst Daily Return": float(r.min()),
                "Positive Day (%)": float((r > 0).mean() * 100),
                "Ending Value": float(initial_investment * (1.0 + cumulative)),
                "Skewness": float(r.skew()),
                "Excess Kurtosis": float(r.kurt()),
                f"Historical VaR {var_confidence:.0%} (Daily Loss)": var_loss,
                f"Historical CVaR {var_confidence:.0%} (Daily Loss)": cvar_loss,
                "Longest Drawdown (Trading Days)": _longest_drawdown_duration(drawdowns[ticker]),
            }
        )
    return pd.DataFrame(rows).set_index("Ticker"), returns, wealth, drawdowns


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(denominator) or abs(denominator) <= EPS:
        if numerator > 0:
            return np.inf
        if numerator < 0:
            return -np.inf
        return np.nan
    return float(numerator / denominator)


def _longest_drawdown_duration(drawdown: pd.Series) -> int:
    longest = current = 0
    for value in drawdown.fillna(0.0).to_numpy():
        if value < -EPS:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


# ---------------------------------------------------------------------------
# Covariance and optimization
# ---------------------------------------------------------------------------

def estimate_covariance(
    returns: pd.DataFrame,
    method: str = "sample",
    ridge: float = 1e-10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tickers = list(returns.columns)
    warnings_list: list[str] = []
    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf

            daily = LedoitWolf().fit(returns.to_numpy()).covariance_
        except ImportError:
            warnings_list.append("scikit-learn unavailable; sample covariance used instead of Ledoit-Wolf.")
            daily = returns.cov().to_numpy()
    else:
        daily = returns.cov().to_numpy()

    annual = np.asarray(daily, dtype=float) * TRADING_DAYS
    annual = (annual + annual.T) / 2.0
    if not np.isfinite(annual).all():
        raise ValueError("Covariance matrix contains non-finite values.")
    eigvals, eigvecs = np.linalg.eigh(annual)
    max_eig = max(float(np.max(eigvals)), 1.0)
    floor = max(float(ridge) * max_eig, 1e-14)
    adjusted = bool(np.min(eigvals) < floor)
    clipped = np.maximum(eigvals, floor)
    annual_psd = eigvecs @ np.diag(clipped) @ eigvecs.T
    annual_psd = (annual_psd + annual_psd.T) / 2.0
    diagnostics = {
        "Method Requested": method,
        "Method Used": "sample" if method == "sample" or warnings_list else "ledoit_wolf",
        "Minimum Eigenvalue Before": float(np.min(eigvals)),
        "Minimum Eigenvalue After": float(np.min(clipped)),
        "Maximum Eigenvalue": float(np.max(clipped)),
        "Condition Number": float(np.max(clipped) / np.min(clipped)),
        "PSD Adjustment Applied": adjusted,
        "Warnings": warnings_list,
    }
    return pd.DataFrame(annual_psd, index=tickers, columns=tickers), diagnostics


def portfolio_statistics(weights: np.ndarray, expected_returns: np.ndarray, covariance: np.ndarray, rf: float) -> dict[str, float]:
    ret = float(np.dot(weights, expected_returns))
    variance = float(weights @ covariance @ weights)
    risk = float(math.sqrt(max(variance, 0.0)))
    return {"Return": ret, "Risk": risk, "Sharpe Ratio": _safe_ratio(ret - rf, risk)}


def _project_box_simplex(vector: np.ndarray, lower: float, upper: float, target: float = 1.0) -> np.ndarray:
    n = len(vector)
    if n * lower > target + 1e-12 or n * upper < target - 1e-12:
        raise ValueError("Infeasible box-simplex projection.")
    lo = float(np.min(vector - upper) - abs(target))
    hi = float(np.max(vector - lower) + abs(target))
    for _ in range(200):
        mid = (lo + hi) / 2.0
        projected = np.clip(vector - mid, lower, upper)
        if projected.sum() > target:
            lo = mid
        else:
            hi = mid
    projected = np.clip(vector - (lo + hi) / 2.0, lower, upper)
    residual = target - projected.sum()
    if abs(residual) > 1e-10:
        free = np.where((projected > lower + 1e-10) & (projected < upper - 1e-10))[0]
        if len(free):
            projected[free] += residual / len(free)
    return projected


def generate_feasible_weights(
    count: int,
    n_assets: int,
    lower: float,
    upper: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if lower == 0.0 and upper >= 1.0:
        return rng.dirichlet(np.ones(n_assets), size=count)
    raw = rng.normal(size=(count, n_assets))
    return np.vstack([_project_box_simplex(row, lower, upper) for row in raw])


def simulate_portfolios(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    count: int,
    min_weight: float,
    max_weight: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    tickers = list(expected_returns.index)
    rng = np.random.default_rng(seed)
    weights = generate_feasible_weights(count, len(tickers), min_weight, max_weight, rng)
    mu = expected_returns.to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)
    port_returns = weights @ mu
    variances = np.einsum("ij,jk,ik->i", weights, sigma, weights)
    risks = np.sqrt(np.maximum(variances, 0.0))
    sharpes = np.divide(
        port_returns - risk_free_rate,
        risks,
        out=np.full_like(port_returns, np.nan, dtype=float),
        where=risks > EPS,
    )
    data = {
        "Portfolio Return": port_returns,
        "Portfolio Risk": risks,
        "Sharpe Ratio": sharpes,
    }
    for i, ticker in enumerate(tickers):
        data[f"Weight {ticker}"] = weights[:, i]
    frame = pd.DataFrame(data)
    max_idx = int(frame["Sharpe Ratio"].replace([np.inf, -np.inf], np.nan).idxmax())
    min_idx = int(frame["Portfolio Risk"].idxmin())
    return frame, _portfolio_row_to_dict(frame.loc[max_idx], tickers, "Monte Carlo max Sharpe"), _portfolio_row_to_dict(frame.loc[min_idx], tickers, "Monte Carlo minimum volatility")


def _portfolio_row_to_dict(row: pd.Series, tickers: Sequence[str], label: str) -> dict[str, Any]:
    return {
        "Approach": label,
        "Success": True,
        "Return": float(row["Portfolio Return"]),
        "Risk": float(row["Portfolio Risk"]),
        "Sharpe Ratio": float(row["Sharpe Ratio"]),
        "Weights": {ticker: float(row[f"Weight {ticker}"]) for ticker in tickers},
    }


def _feasible_starts(n: int, lower: float, upper: float, seed: int, count: int = 12) -> list[np.ndarray]:
    starts = [_project_box_simplex(np.full(n, 1.0 / n), lower, upper)]
    rng = np.random.default_rng(seed)
    starts.extend(generate_feasible_weights(max(count - 1, 0), n, lower, upper, rng))
    return starts


def _validate_solution(weights: np.ndarray, lower: float, upper: float, tol: float = 1e-6) -> bool:
    return bool(
        np.isfinite(weights).all()
        and abs(weights.sum() - 1.0) <= tol
        and np.min(weights) >= lower - tol
        and np.max(weights) <= upper + tol
    )


def optimize_minimum_variance(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    seed: int,
) -> dict[str, Any]:
    mu = expected_returns.to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)
    tickers = list(expected_returns.index)

    def objective(w: np.ndarray) -> float:
        return float(w @ sigma @ w)

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    best = None
    messages = []
    for start in _feasible_starts(len(tickers), min_weight, max_weight, seed, count=4):
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(min_weight, max_weight)] * len(tickers),
            constraints=constraints,
            options={"maxiter": 2_000, "ftol": 1e-12, "disp": False},
        )
        messages.append(result.message)
        if result.success and _validate_solution(result.x, min_weight, max_weight):
            if best is None or result.fun < best.fun:
                best = result
    if best is None:
        return {"Approach": "Optimized minimum variance", "Success": False, "Message": "; ".join(map(str, messages))}
    weights = _clean_weights(best.x, min_weight, max_weight)
    stats = portfolio_statistics(weights, mu, sigma, risk_free_rate)
    return {
        "Approach": "Optimized minimum variance",
        "Success": True,
        **stats,
        "Weights": dict(zip(tickers, map(float, weights))),
        "Message": str(best.message),
    }


def optimize_maximum_sharpe(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    seed: int,
) -> dict[str, Any]:
    mu = expected_returns.to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)
    tickers = list(expected_returns.index)

    def objective(w: np.ndarray) -> float:
        stats = portfolio_statistics(w, mu, sigma, risk_free_rate)
        sharpe = stats["Sharpe Ratio"]
        if not np.isfinite(sharpe):
            return 1e12 if sharpe < 0 or np.isnan(sharpe) else -1e12
        return -sharpe

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    best = None
    messages = []
    for start in _feasible_starts(len(tickers), min_weight, max_weight, seed, count=20):
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(min_weight, max_weight)] * len(tickers),
            constraints=constraints,
            options={"maxiter": 3_000, "ftol": 1e-12, "disp": False},
        )
        messages.append(result.message)
        if result.success and _validate_solution(result.x, min_weight, max_weight):
            if best is None or result.fun < best.fun:
                best = result
    if best is None:
        return {"Approach": "Numerically optimized max Sharpe", "Success": False, "Message": "; ".join(map(str, messages))}
    weights = _clean_weights(best.x, min_weight, max_weight)
    stats = portfolio_statistics(weights, mu, sigma, risk_free_rate)
    return {
        "Approach": "Numerically optimized max Sharpe",
        "Success": True,
        **stats,
        "Weights": dict(zip(tickers, map(float, weights))),
        "Message": str(best.message),
        "Method Note": "Multi-start SLSQP numerical solution; not described as a symbolic or guaranteed exact solution.",
    }


def _clean_weights(weights: np.ndarray, lower: float, upper: float) -> np.ndarray:
    cleaned = np.asarray(weights, dtype=float).copy()
    cleaned[np.abs(cleaned) < 1e-10] = 0.0
    cleaned = np.clip(cleaned, lower, upper)
    return _project_box_simplex(cleaned, lower, upper)


def _extreme_return_weights(mu: np.ndarray, lower: float, upper: float, maximize: bool) -> np.ndarray:
    objective = -mu if maximize else mu
    result = linprog(
        objective,
        A_eq=np.ones((1, len(mu))),
        b_eq=np.array([1.0]),
        bounds=[(lower, upper)] * len(mu),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Linear return-bound optimization failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def build_efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    min_variance_solution: Mapping[str, Any],
    points: int,
    min_weight: float,
    max_weight: float,
    seed: int,
) -> pd.DataFrame:
    if not min_variance_solution.get("Success"):
        return pd.DataFrame()
    tickers = list(expected_returns.index)
    mu = expected_returns.to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)
    gmv_weights = np.array([min_variance_solution["Weights"][t] for t in tickers], dtype=float)
    gmv_return = float(mu @ gmv_weights)
    max_return_weights = _extreme_return_weights(mu, min_weight, max_weight, maximize=True)
    max_return = float(mu @ max_return_weights)
    if max_return < gmv_return + 1e-12:
        targets = np.array([gmv_return])
    else:
        targets = np.linspace(gmv_return, max_return, points)

    rows: list[dict[str, Any]] = []
    previous = gmv_weights
    rng = np.random.default_rng(seed)
    for target in targets:
        if max_return > gmv_return + EPS:
            fraction = (target - gmv_return) / (max_return - gmv_return)
        else:
            fraction = 0.0
        interpolated = _project_box_simplex(
            (1.0 - fraction) * gmv_weights + fraction * max_return_weights,
            min_weight,
            max_weight,
        )
        starts = [previous, interpolated]
        starts.extend(generate_feasible_weights(3, len(tickers), min_weight, max_weight, rng))
        best = None
        for start in starts:
            result = minimize(
                lambda w: float(w @ sigma @ w),
                start,
                method="SLSQP",
                bounds=[(min_weight, max_weight)] * len(tickers),
                constraints=[
                    {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                    {"type": "eq", "fun": lambda w, target=target: float(mu @ w - target)},
                ],
                options={"maxiter": 2_000, "ftol": 1e-12, "disp": False},
            )
            if result.success and _validate_solution(result.x, min_weight, max_weight, tol=2e-5):
                if abs(float(mu @ result.x - target)) <= 2e-5 and (best is None or result.fun < best.fun):
                    best = result
        if best is None:
            continue
        weights = _clean_weights(best.x, min_weight, max_weight)
        stats = portfolio_statistics(weights, mu, sigma, risk_free_rate)
        row: dict[str, Any] = {"Target Return": float(target), **stats}
        for ticker, weight in zip(tickers, weights):
            row[f"Weight {ticker}"] = float(weight)
        rows.append(row)
        previous = weights
    return pd.DataFrame(rows).sort_values("Return", ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Bootstrap, rolling statistics, and walk-forward analysis
# ---------------------------------------------------------------------------

def _moving_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    block = min(max(block_size, 1), n)
    pieces: list[np.ndarray] = []
    while sum(len(x) for x in pieces) < n:
        start = int(rng.integers(0, n - block + 1))
        pieces.append(np.arange(start, start + block))
    return np.concatenate(pieces)[:n]


def bootstrap_metrics(
    returns: pd.DataFrame,
    risk_free_rate: float,
    samples: int,
    block_size: int,
    confidence_level: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if samples <= 0 or returns.empty:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    n, k = returns.shape
    values = returns.to_numpy(dtype=float)
    cagr_samples = np.empty((samples, k))
    vol_samples = np.empty((samples, k))
    sharpe_samples = np.empty((samples, k))
    for i in range(samples):
        idx = _moving_block_indices(n, block_size, rng)
        sample = values[idx]
        means = sample.mean(axis=0) * TRADING_DAYS
        vols = sample.std(axis=0, ddof=1) * math.sqrt(TRADING_DAYS)
        log_growth = np.log1p(np.clip(sample, -0.999999999, None)).sum(axis=0)
        cagr_samples[i] = np.exp(log_growth * TRADING_DAYS / n) - 1.0
        vol_samples[i] = vols
        sharpe_samples[i] = np.divide(
            means - risk_free_rate,
            vols,
            out=np.full(k, np.nan),
            where=vols > EPS,
        )
    alpha = (1.0 - confidence_level) / 2.0
    rows = []
    for j, ticker in enumerate(returns.columns):
        for metric, array in (
            ("CAGR", cagr_samples[:, j]),
            ("Annualized Volatility", vol_samples[:, j]),
            ("Sharpe Ratio", sharpe_samples[:, j]),
        ):
            rows.append(
                {
                    "Ticker": ticker,
                    "Metric": metric,
                    "Bootstrap Median": float(np.nanmedian(array)),
                    "CI Lower": float(np.nanquantile(array, alpha)),
                    "CI Upper": float(np.nanquantile(array, 1.0 - alpha)),
                    "Confidence Level": confidence_level,
                    "Samples": samples,
                    "Block Size": block_size,
                }
            )
    pairwise = pd.DataFrame()
    if k == 2:
        a, b = returns.columns
        diff = sharpe_samples[:, 0] - sharpe_samples[:, 1]
        probability = float(np.nanmean(diff > 0))
        if probability >= 0.90:
            classification = f"{a} Sharpe advantage is comparatively robust in the bootstrap."
        elif probability <= 0.10:
            classification = f"{b} Sharpe advantage is comparatively robust in the bootstrap."
        else:
            classification = "Pairwise Sharpe difference is statistically inconclusive at the selected threshold."
        pairwise = pd.DataFrame(
            [
                {
                    "Ticker A": a,
                    "Ticker B": b,
                    "P(Sharpe A > Sharpe B)": probability,
                    "Median Sharpe Difference": float(np.nanmedian(diff)),
                    "CI Lower": float(np.nanquantile(diff, alpha)),
                    "CI Upper": float(np.nanquantile(diff, 1.0 - alpha)),
                    "Classification": classification,
                }
            ]
        )
    return pd.DataFrame(rows), pairwise


def calculate_rolling_metrics(
    returns: pd.DataFrame,
    risk_free_rate: float,
    windows: Sequence[int],
) -> dict[str, pd.DataFrame]:
    """Calculate all feasible rolling metrics without emitting empty tables."""
    output: dict[str, pd.DataFrame] = {}
    for window in sorted(set(int(w) for w in windows)):
        if window < 2 or window > len(returns):
            continue
        mean = returns.rolling(window).mean() * TRADING_DAYS
        vol = returns.rolling(window).std(ddof=1) * math.sqrt(TRADING_DAYS)
        sharpe = (mean - risk_free_rate) / vol.replace(0, np.nan)
        output[f"Rolling Return {window}"] = mean
        output[f"Rolling Volatility {window}"] = vol
        output[f"Rolling Sharpe {window}"] = sharpe
        output[f"Rolling Correlation {window}"] = returns.rolling(window).corr()
    return output


def walk_forward_backtest(
    returns: pd.DataFrame,
    risk_free_rate: float,
    config: AnalysisConfig,
    seed: int,
) -> dict[str, Any]:
    """Run an adaptive walk-forward test for every usable horizon.

    The configured training window is treated as a ceiling. Shorter histories use
    roughly 60% of available observations for training, subject to a practical
    minimum. This makes the test available for a one-year scenario while retaining
    the longer training window for deeper histories.
    """
    n_obs = len(returns)
    if n_obs < 100:
        return {"Success": False, "Message": "Fewer than 100 returns are available for walk-forward validation."}

    step = min(int(config.walk_forward_rebalance_days), max(21, n_obs // 6))
    minimum_train = min(126, max(63, n_obs // 2))
    train = min(int(config.walk_forward_train_days), max(minimum_train, int(n_obs * 0.60)))
    if train + step >= n_obs:
        train = max(63, n_obs - 2 * step)
    if train < 63 or train + step >= n_obs:
        return {"Success": False, "Message": "Insufficient data after adaptive walk-forward window selection."}

    strategy_parts: list[pd.Series] = []
    equal_parts: list[pd.Series] = []
    weight_rows: list[dict[str, Any]] = []
    previous_weights = np.full(returns.shape[1], 1.0 / returns.shape[1])
    tickers = list(returns.columns)
    for start in range(train, n_obs, step):
        stop = min(start + step, n_obs)
        training = returns.iloc[start - train : start]
        test = returns.iloc[start:stop]
        if test.empty:
            continue
        mu = training.mean() * TRADING_DAYS
        covariance, _ = estimate_covariance(training, config.covariance_method, config.covariance_ridge)
        optimized = optimize_maximum_sharpe(
            mu, covariance, risk_free_rate, config.min_weight, config.max_weight, seed + start
        )
        if not optimized.get("Success"):
            continue
        weights = np.array([optimized["Weights"][t] for t in tickers])
        part = test @ weights
        turnover = float(np.abs(weights - previous_weights).sum())
        if len(part):
            part = part.copy()
            part.iloc[0] -= turnover * config.transaction_cost_bps / 10_000.0
        strategy_parts.append(part)
        equal_parts.append(test.mean(axis=1))
        weight_rows.append({"Date": test.index[0], **dict(zip(tickers, weights)), "Turnover": turnover})
        previous_weights = weights
    if not strategy_parts:
        return {"Success": False, "Message": "No walk-forward optimization window succeeded."}
    strategy = pd.concat(strategy_parts).sort_index()
    equal = pd.concat(equal_parts).sort_index()
    comparison = pd.DataFrame({"Walk-Forward Max Sharpe": strategy, "Equal Weight": equal})
    summary = _return_series_summary(comparison, risk_free_rate)
    return {
        "Success": True,
        "Training Days": train,
        "Rebalance Days": step,
        "Daily Returns": comparison,
        "Wealth": (1.0 + comparison).cumprod() * config.initial_investment,
        "Weights": pd.DataFrame(weight_rows).set_index("Date"),
        "Summary": summary,
    }


def _return_series_summary(returns: pd.DataFrame, rf: float) -> pd.DataFrame:
    rows = []
    years = max(len(returns) / TRADING_DAYS, 1 / TRADING_DAYS)
    wealth = (1.0 + returns).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    for column in returns:
        arithmetic = float(returns[column].mean() * TRADING_DAYS)
        vol = float(returns[column].std(ddof=1) * math.sqrt(TRADING_DAYS))
        rows.append(
            {
                "Strategy": column,
                "CAGR": float(wealth[column].iloc[-1] ** (1.0 / years) - 1.0),
                "Annualized Return": arithmetic,
                "Annualized Volatility": vol,
                "Sharpe Ratio": _safe_ratio(arithmetic - rf, vol),
                "Maximum Drawdown": float(dd[column].min()),
            }
        )
    return pd.DataFrame(rows).set_index("Strategy")


# ---------------------------------------------------------------------------
# Scenario engine and cross-horizon comparisons
# ---------------------------------------------------------------------------

def run_single_scenario(
    prices: pd.DataFrame,
    horizon: int,
    end_date: pd.Timestamp,
    config: AnalysisConfig,
) -> ScenarioResult:
    rf = risk_free_rate_for_horizon(config.risk_free_rate, horizon)
    status, requested_start, actual_start, actual_end, coverage_ratio, coverage_report, common = prepare_scenario(
        prices, horizon, end_date, config
    )
    result = ScenarioResult(
        horizon_years=horizon,
        status=status,
        requested_start=requested_start,
        requested_end=end_date,
        actual_start=actual_start,
        actual_end=actual_end,
        coverage_ratio=coverage_ratio,
        observations=len(common),
        coverage_report=coverage_report,
    )
    if status == "Skipped—insufficient common history":
        result.warnings.append(
            f"Requested {horizon}-year scenario skipped: {len(common)} common observations and {coverage_ratio:.1%} calendar coverage."
        )
        return result

    metrics, returns, wealth, drawdowns = calculate_asset_metrics(
        common, rf, config.initial_investment, config.var_confidence
    )
    covariance, covariance_diagnostics = estimate_covariance(
        returns, config.covariance_method, config.covariance_ridge
    )
    expected_returns = returns.mean() * TRADING_DAYS
    correlation = returns.corr()
    mc, mc_max, mc_min = simulate_portfolios(
        expected_returns,
        covariance,
        rf,
        config.num_portfolios,
        config.min_weight,
        config.max_weight,
        config.random_seed + horizon,
    )
    optimized_min = optimize_minimum_variance(
        expected_returns,
        covariance,
        rf,
        config.min_weight,
        config.max_weight,
        config.random_seed + horizon,
    )
    optimized_max = optimize_maximum_sharpe(
        expected_returns,
        covariance,
        rf,
        config.min_weight,
        config.max_weight,
        config.random_seed + 1000 + horizon,
    )
    frontier = build_efficient_frontier(
        expected_returns,
        covariance,
        rf,
        optimized_min,
        config.frontier_points,
        config.min_weight,
        config.max_weight,
        config.random_seed + 2000 + horizon,
    )
    bootstrap_summary, pairwise = bootstrap_metrics(
        returns,
        rf,
        config.bootstrap_samples,
        config.bootstrap_block_size,
        config.confidence_level,
        config.random_seed + 3000 + horizon,
    )
    rolling = calculate_rolling_metrics(returns, rf, config.rolling_windows) if config.enable_rolling else {}
    walk_forward = (
        walk_forward_backtest(returns, rf, config, config.random_seed + 4000 + horizon)
        if config.enable_walk_forward
        else {}
    )
    result.prices = common
    result.returns = returns
    result.asset_metrics = metrics
    result.wealth = wealth
    result.drawdowns = drawdowns
    result.covariance = covariance
    result.correlation = correlation
    result.covariance_diagnostics = covariance_diagnostics
    result.monte_carlo = mc
    result.monte_carlo_max_sharpe = mc_max
    result.monte_carlo_min_volatility = mc_min
    result.optimized_max_sharpe = optimized_max
    result.optimized_min_variance = optimized_min
    result.frontier = frontier
    result.bootstrap_summary = bootstrap_summary
    result.pairwise_bootstrap = pairwise
    result.rolling_metrics = rolling
    result.walk_forward = walk_forward
    result.warnings.extend(covariance_diagnostics.get("Warnings", []))
    return result


def analyze_prices(
    prices: pd.DataFrame,
    config: AnalysisConfig,
    metadata: pd.DataFrame | None = None,
    fx_report: pd.DataFrame | None = None,
    inherited_warnings: Sequence[str] = (),
) -> AnalysisResult:
    """Run all calculations on already normalized, common-basis price series."""
    cfg = config.normalized()
    validation_messages = cfg.validate()
    cleaned = prices.copy()
    cleaned.columns = [str(c).upper() for c in cleaned.columns]
    missing_columns = [t for t in cfg.tickers if t not in cleaned.columns]
    if missing_columns:
        raise ValueError(f"Price data are missing requested tickers: {', '.join(missing_columns)}")
    cleaned = cleaned.loc[:, list(cfg.tickers)].apply(pd.to_numeric, errors="coerce")
    cleaned.index = pd.to_datetime(cleaned.index)
    if getattr(cleaned.index, "tz", None) is not None:
        cleaned.index = cleaned.index.tz_localize(None)
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index().dropna(how="all")
    if cleaned.empty:
        raise ValueError("No usable prices remain after cleaning.")
    invalid = [ticker for ticker in cfg.tickers if cleaned[ticker].dropna().empty]
    if invalid:
        raise ValueError(f"No usable price observations for: {', '.join(invalid)}")

    end = min(_resolve_end_date(cfg.end_date), cleaned.index.max().normalize()) if cfg.end_date else cleaned.index.max().normalize()
    scenarios = {h: run_single_scenario(cleaned, h, end, cfg) for h in cfg.horizons}
    metadata_frame = metadata.copy() if metadata is not None else pd.DataFrame(index=list(cfg.tickers))
    if "Name" not in metadata_frame:
        metadata_frame["Name"] = metadata_frame.index
    if "Currency" not in metadata_frame:
        metadata_frame["Currency"] = cfg.base_currency or "UNSPECIFIED"
    quality = build_data_quality_report(cleaned)
    fx_frame = fx_report.copy() if fx_report is not None else pd.DataFrame()
    cross = compare_scenarios(scenarios, cfg.tickers)
    all_warnings = list(inherited_warnings) + validation_messages
    for scenario in scenarios.values():
        all_warnings.extend(scenario.warnings)
    interpretation = generate_interpretation(scenarios, cross, all_warnings)
    result = AnalysisResult(
        config=cfg,
        metadata=metadata_frame,
        raw_prices=cleaned,
        analysis_prices=cleaned,
        data_quality=quality,
        fx_report=fx_frame,
        scenarios=scenarios,
        asset_metrics_long=cross["asset_metrics_long"],
        scenario_status=cross["scenario_status"],
        ranking_matrix=cross["ranking_matrix"],
        horizon_wins=cross["horizon_wins"],
        optimized_weights=cross["optimized_weights"],
        weight_stability=cross["weight_stability"],
        optimized_portfolios=cross["optimized_portfolios"],
        dominance_assessment=cross["dominance_assessment"],
        interpretation=interpretation,
        warnings=all_warnings,
    )
    if cfg.export_results:
        result.export_paths = export_analysis(result)
    return result


def run_analysis(config: AnalysisConfig) -> AnalysisResult:
    """Fetch live market data, normalize currencies, and run the complete analysis."""
    cfg = config.normalized()
    validation_messages = cfg.validate()
    metadata = fetch_metadata(cfg.tickers)
    raw_prices = fetch_price_data(cfg)
    analysis_prices, fx_report, currency_warnings = convert_prices_to_base(raw_prices, metadata, cfg)
    result = analyze_prices(
        analysis_prices,
        cfg,
        metadata=metadata,
        fx_report=fx_report,
        inherited_warnings=validation_messages + currency_warnings,
    )
    result.raw_prices = raw_prices
    result.analysis_prices = analysis_prices
    return result


def compare_scenarios(scenarios: Mapping[int, ScenarioResult], tickers: Sequence[str]) -> dict[str, Any]:
    status_rows = []
    metric_frames = []
    weight_rows = []
    optimized_rows = []
    for horizon, scenario in sorted(scenarios.items()):
        status_rows.append(
            {
                "Horizon (Years)": horizon,
                "Status": scenario.status,
                "Requested Start": scenario.requested_start,
                "Actual Start": scenario.actual_start,
                "Actual End": scenario.actual_end,
                "Coverage (%)": scenario.coverage_ratio * 100,
                "Observations": scenario.observations,
            }
        )
        if not scenario.valid:
            continue
        metrics = scenario.asset_metrics.copy()
        metrics.insert(0, "Horizon (Years)", horizon)
        metrics.insert(1, "Ticker", metrics.index)
        metric_frames.append(metrics.reset_index(drop=True))
        for label, portfolio in (
            ("Optimized Max Sharpe", scenario.optimized_max_sharpe),
            ("Optimized Minimum Variance", scenario.optimized_min_variance),
            ("Monte Carlo Max Sharpe", scenario.monte_carlo_max_sharpe),
            ("Monte Carlo Minimum Volatility", scenario.monte_carlo_min_volatility),
        ):
            if portfolio.get("Success"):
                optimized_rows.append(
                    {
                        "Horizon (Years)": horizon,
                        "Approach": label,
                        "Return": portfolio.get("Return"),
                        "Risk": portfolio.get("Risk"),
                        "Sharpe Ratio": portfolio.get("Sharpe Ratio"),
                        **{f"Weight {t}": portfolio.get("Weights", {}).get(t, np.nan) for t in tickers},
                    }
                )
        if scenario.optimized_max_sharpe.get("Success"):
            weight_rows.append(
                {
                    "Horizon (Years)": horizon,
                    **{t: scenario.optimized_max_sharpe["Weights"].get(t, np.nan) for t in tickers},
                }
            )

    asset_long = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    scenario_status = pd.DataFrame(status_rows).set_index("Horizon (Years)")
    optimized_weights = pd.DataFrame(weight_rows).set_index("Horizon (Years)") if weight_rows else pd.DataFrame(columns=tickers)
    optimized_portfolios = pd.DataFrame(optimized_rows)

    ranking_matrix = pd.DataFrame()
    horizon_wins = pd.DataFrame()
    if not asset_long.empty:
        directions = {
            "CAGR": False,
            "Arithmetic Annualized Return": False,
            "Annualized Volatility": True,
            "Sharpe Ratio": False,
            "Sortino Ratio": False,
            "Maximum Drawdown": False,
            "Calmar Ratio": False,
        }
        rank_rows = []
        win_counts = {ticker: {metric: 0 for metric in directions} for ticker in tickers}
        for horizon, group in asset_long.groupby("Horizon (Years)"):
            indexed = group.set_index("Ticker")
            for metric, ascending in directions.items():
                ranks = indexed[metric].rank(method="min", ascending=ascending)
                for ticker, rank in ranks.items():
                    rank_rows.append(
                        {
                            "Horizon (Years)": horizon,
                            "Ticker": ticker,
                            "Metric": metric,
                            "Value": indexed.loc[ticker, metric],
                            "Rank": rank,
                        }
                    )
                    if rank == 1:
                        win_counts[ticker][metric] += 1
        ranking_matrix = pd.DataFrame(rank_rows)
        horizon_wins = pd.DataFrame.from_dict(win_counts, orient="index")
        horizon_wins.index.name = "Ticker"

    weight_stability = pd.DataFrame()
    if not optimized_weights.empty:
        weight_stability = pd.DataFrame(
            {
                "Mean Weight": optimized_weights.mean(),
                "Median Weight": optimized_weights.median(),
                "Minimum Weight": optimized_weights.min(),
                "Maximum Weight": optimized_weights.max(),
                "Weight Range": optimized_weights.max() - optimized_weights.min(),
                "Weight Std. Dev.": optimized_weights.std(ddof=0),
                "Material Allocation Count (>1%)": (optimized_weights > 0.01).sum(),
                "Largest Adjacent Shift": optimized_weights.diff().abs().max().fillna(0.0),
            }
        )
        weight_stability.index.name = "Ticker"

    dominance = assess_dominance(asset_long, tickers)
    return {
        "asset_metrics_long": asset_long,
        "scenario_status": scenario_status,
        "ranking_matrix": ranking_matrix,
        "horizon_wins": horizon_wins,
        "optimized_weights": optimized_weights,
        "weight_stability": weight_stability,
        "optimized_portfolios": optimized_portfolios,
        "dominance_assessment": dominance,
    }


def assess_dominance(asset_long: pd.DataFrame, tickers: Sequence[str]) -> str:
    if len(tickers) != 2 or asset_long.empty:
        return "Formal pairwise dominance classification is produced only for exactly two tickers."
    a, b = tickers
    comparisons = {
        "CAGR": "higher return",
        "Sharpe Ratio": "higher Sharpe ratio",
        "Sortino Ratio": "higher Sortino ratio",
        "Annualized Volatility": "lower volatility",
        "Maximum Drawdown": "less severe maximum drawdown",
    }
    counts = {a: {}, b: {}}
    valid_horizons = sorted(asset_long["Horizon (Years)"].unique())
    for metric in comparisons:
        counts[a][metric] = counts[b][metric] = 0
        for horizon in valid_horizons:
            group = asset_long[asset_long["Horizon (Years)"] == horizon].set_index("Ticker")
            av, bv = group.loc[a, metric], group.loc[b, metric]
            if np.isclose(av, bv, equal_nan=False):
                continue
            lower_is_better = metric == "Annualized Volatility"
            if (av < bv) if lower_is_better else (av > bv):
                counts[a][metric] += 1
            else:
                counts[b][metric] += 1
    n = len(valid_horizons)
    complete_a = all(counts[a][m] == n for m in comparisons)
    complete_b = all(counts[b][m] == n for m in comparisons)
    if complete_a or complete_b:
        winner = a if complete_a else b
        classification = f"Complete historical dominance across all tested metrics and valid horizons: {winner}."
    elif counts[a]["CAGR"] == n and counts[a]["Sharpe Ratio"] == n:
        classification = f"{a} shows historical return and risk-adjusted dominance, but not complete dominance."
    elif counts[b]["CAGR"] == n and counts[b]["Sharpe Ratio"] == n:
        classification = f"{b} shows historical return and risk-adjusted dominance, but not complete dominance."
    else:
        classification = "No complete dominance; the comparison is horizon-sensitive or reflects a return-versus-risk trade-off."
    details = []
    for metric, description in comparisons.items():
        details.append(f"{a} wins {counts[a][metric]}/{n} and {b} wins {counts[b][metric]}/{n} horizons on {description}")
    return classification + " " + "; ".join(details) + "."


def generate_interpretation(
    scenarios: Mapping[int, ScenarioResult],
    cross: Mapping[str, Any],
    warnings_list: Sequence[str],
) -> list[str]:
    lines: list[str] = []
    for horizon, scenario in sorted(scenarios.items()):
        if not scenario.valid:
            lines.append(f"{horizon}Y: skipped because common history did not satisfy coverage and observation thresholds.")
            continue
        metrics = scenario.asset_metrics
        return_winner = metrics["CAGR"].idxmax()
        sharpe_winner = metrics["Sharpe Ratio"].replace([np.inf, -np.inf], np.nan).idxmax()
        volatility_winner = metrics["Annualized Volatility"].idxmin()
        drawdown_winner = metrics["Maximum Drawdown"].idxmax()
        lines.append(
            f"{horizon}Y ({scenario.status}, {scenario.observations} common prices): highest CAGR {return_winner}; "
            f"highest Sharpe {sharpe_winner}; lowest volatility {volatility_winner}; least severe drawdown {drawdown_winner}."
        )
    stability = cross.get("weight_stability", pd.DataFrame())
    if isinstance(stability, pd.DataFrame) and not stability.empty:
        unstable = stability[stability["Weight Range"] > 0.25].index.tolist()
        if unstable:
            lines.append("Optimized maximum-Sharpe weights are materially horizon-sensitive for: " + ", ".join(unstable) + ".")
        else:
            lines.append("Optimized maximum-Sharpe weights remain comparatively stable across valid horizons.")
    lines.append(str(cross.get("dominance_assessment", "")))
    lines.append(
        "The analysis is historical and mathematical. It excludes valuation, earnings quality, competitive position, "
        "macroeconomics, regulation, taxes, transaction frictions unless configured, and forward-looking fundamentals."
    )
    if warnings_list:
        lines.append(f"Data or model warnings recorded: {len(warnings_list)}. Review the warnings and coverage tables before interpretation.")
    return lines


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def _ticker_colors(tickers: Sequence[str]) -> dict[str, str]:
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3", "C4"])
    return {ticker: cycle[i % len(cycle)] for i, ticker in enumerate(tickers)}


def plot_scenario(scenario: ScenarioResult, show: bool = True) -> dict[str, plt.Figure]:
    if not scenario.valid:
        return {}
    tickers = list(scenario.prices.columns)
    colors = _ticker_colors(tickers)
    figures: dict[str, plt.Figure] = {}

    fig, ax = plt.subplots(figsize=(10, 6))
    mc = scenario.monte_carlo
    scatter = ax.scatter(
        mc["Portfolio Risk"] * 100,
        mc["Portfolio Return"] * 100,
        c=mc["Sharpe Ratio"],
        cmap="viridis",
        alpha=0.45,
        s=15,
        linewidths=0,
        label="Monte Carlo portfolios",
    )
    fig.colorbar(scatter, ax=ax, label="Sharpe ratio")
    if not scenario.frontier.empty:
        ax.plot(scenario.frontier["Risk"] * 100, scenario.frontier["Return"] * 100, linewidth=2, label="Efficient frontier")
    for ticker in tickers:
        metric = scenario.asset_metrics.loc[ticker]
        ax.scatter(metric["Annualized Volatility"] * 100, metric["Arithmetic Annualized Return"] * 100, s=80, marker="o", color=colors[ticker], label=ticker)
    _plot_portfolio_marker(ax, scenario.optimized_max_sharpe, "Optimized max Sharpe", "*", 220)
    _plot_portfolio_marker(ax, scenario.optimized_min_variance, "Global minimum variance", "D", 90)
    ax.set_title(f"{scenario.horizon_years}-Year Risk–Return Analysis")
    ax.set_xlabel("Annualized volatility (%)")
    ax.set_ylabel("Arithmetic annualized return (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    figures[f"{scenario.horizon_years}Y_frontier"] = fig

    fig, ax = plt.subplots(figsize=(10, 5))
    for ticker in tickers:
        ax.plot(scenario.wealth.index, scenario.wealth[ticker], label=ticker, color=colors[ticker])
    ax.set_title(f"{scenario.horizon_years}-Year Growth of Initial Investment")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    figures[f"{scenario.horizon_years}Y_wealth"] = fig

    fig, ax = plt.subplots(figsize=(10, 5))
    for ticker in tickers:
        ax.plot(scenario.drawdowns.index, scenario.drawdowns[ticker] * 100, label=ticker, color=colors[ticker])
    ax.set_title(f"{scenario.horizon_years}-Year Drawdowns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    figures[f"{scenario.horizon_years}Y_drawdown"] = fig

    if show:
        plt.show()
    return figures


def _plot_portfolio_marker(ax: plt.Axes, portfolio: Mapping[str, Any], label: str, marker: str, size: int) -> None:
    if portfolio.get("Success"):
        ax.scatter(float(portfolio["Risk"]) * 100, float(portfolio["Return"]) * 100, marker=marker, s=size, label=label, edgecolors="black")


def plot_cross_horizon(result: AnalysisResult, show: bool = True) -> dict[str, plt.Figure]:
    valid = {h: s for h, s in result.scenarios.items() if s.valid}
    if not valid:
        return {}
    tickers = list(result.config.tickers)
    colors = _ticker_colors(tickers)
    figures: dict[str, plt.Figure] = {}

    count = len(valid)
    fig, axes = plt.subplots(1, count, figsize=(6 * count, 5), squeeze=False)
    risk_max = max((s.frontier["Risk"].max() for s in valid.values() if not s.frontier.empty), default=np.nan)
    return_min = min((s.frontier["Return"].min() for s in valid.values() if not s.frontier.empty), default=np.nan)
    return_max = max((s.frontier["Return"].max() for s in valid.values() if not s.frontier.empty), default=np.nan)
    for ax, (horizon, scenario) in zip(axes.flat, sorted(valid.items())):
        if not scenario.frontier.empty:
            ax.plot(scenario.frontier["Risk"] * 100, scenario.frontier["Return"] * 100)
        for ticker in tickers:
            metric = scenario.asset_metrics.loc[ticker]
            ax.scatter(metric["Annualized Volatility"] * 100, metric["Arithmetic Annualized Return"] * 100, color=colors[ticker], label=ticker)
        ax.set_title(f"{horizon}Y")
        ax.set_xlabel("Volatility (%)")
        ax.set_ylabel("Return (%)")
        ax.grid(True, alpha=0.3)
        if np.isfinite(risk_max):
            ax.set_xlim(left=0, right=risk_max * 100 * 1.05)
        if np.isfinite(return_min) and np.isfinite(return_max):
            margin = max((return_max - return_min) * 0.1, 0.01)
            ax.set_ylim((return_min - margin) * 100, (return_max + margin) * 100)
    axes.flat[0].legend()
    fig.suptitle("Efficient Frontiers Across Lookback Horizons")
    fig.tight_layout()
    figures["cross_horizon_frontiers"] = fig

    metric_specs = [
        ("CAGR", "CAGR Across Horizons", "CAGR (%)"),
        ("Annualized Volatility", "Volatility Across Horizons", "Volatility (%)"),
        ("Sharpe Ratio", "Sharpe Ratio Across Horizons", "Sharpe ratio"),
        ("Maximum Drawdown", "Maximum Drawdown Across Horizons", "Maximum drawdown (%)"),
    ]
    long = result.asset_metrics_long
    for metric, title, ylabel in metric_specs:
        fig, ax = plt.subplots(figsize=(9, 5))
        for ticker in tickers:
            subset = long[long["Ticker"] == ticker].sort_values("Horizon (Years)")
            values = subset[metric] * 100 if metric in {"CAGR", "Annualized Volatility", "Maximum Drawdown"} else subset[metric]
            ax.plot(subset["Horizon (Years)"], values, marker="o", label=ticker, color=colors[ticker])
        ax.set_title(title)
        ax.set_xlabel("Lookback horizon (years)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(valid))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        figures[f"cross_horizon_{metric.lower().replace(' ', '_')}"] = fig

    if not result.optimized_weights.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        result.optimized_weights.plot(kind="bar", stacked=True, ax=ax, color=[colors[t] for t in result.optimized_weights.columns])
        ax.set_title("Optimized Maximum-Sharpe Weights Across Horizons")
        ax.set_xlabel("Lookback horizon (years)")
        ax.set_ylabel("Weight")
        ax.set_ylim(0, 1)
        ax.legend(title="Ticker", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        figures["cross_horizon_weights"] = fig

    if not long.empty:
        heat_metrics = ["CAGR", "Annualized Volatility", "Sharpe Ratio", "Maximum Drawdown"]
        pivot_parts = []
        raw_labels = []
        for horizon in sorted(valid):
            subset = long[long["Horizon (Years)"] == horizon].set_index("Ticker")
            for metric in heat_metrics:
                pivot_parts.append(subset.reindex(tickers)[metric].rename(f"{horizon}Y {metric}"))
                raw_labels.append(f"{horizon}Y\n{metric.replace('Annualized ', '').replace('Maximum ', 'Max ')}")
        raw = pd.concat(pivot_parts, axis=1)
        normalized = raw.copy()
        for column in normalized:
            std = normalized[column].std(ddof=0)
            normalized[column] = 0.0 if std <= EPS else (normalized[column] - normalized[column].mean()) / std
        fig, ax = plt.subplots(figsize=(max(10, len(raw.columns) * 1.2), 3 + len(tickers) * 0.6))
        image = ax.imshow(normalized.to_numpy(), aspect="auto", cmap="coolwarm")
        fig.colorbar(image, ax=ax, label="Within-column z-score")
        ax.set_xticks(range(len(raw.columns)), raw_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(tickers)), tickers)
        ax.set_title("Cross-Horizon Metric Heatmap (Standardized Within Each Metric-Horizon Column)")
        fig.tight_layout()
        figures["cross_horizon_heatmap"] = fig

    fig, ax = plt.subplots(figsize=(9, 5))
    average_correlations = []
    horizons = []
    for horizon, scenario in sorted(valid.items()):
        corr = scenario.correlation.to_numpy()
        upper = corr[np.triu_indices_from(corr, k=1)]
        horizons.append(horizon)
        average_correlations.append(float(np.nanmean(upper)))
    ax.plot(horizons, average_correlations, marker="o")
    ax.set_title("Average Pairwise Correlation Across Horizons")
    ax.set_xlabel("Lookback horizon (years)")
    ax.set_ylabel("Average correlation")
    ax.set_xticks(horizons)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    figures["cross_horizon_correlation"] = fig

    if show:
        plt.show()
    return figures


def create_all_visualizations(result: AnalysisResult, show: bool | None = None) -> dict[str, plt.Figure]:
    should_show = result.config.show_charts if show is None else show
    figures: dict[str, plt.Figure] = {}
    for scenario in result.scenarios.values():
        figures.update(plot_scenario(scenario, show=False))
    figures.update(plot_cross_horizon(result, show=False))
    if should_show and figures:
        plt.show()
    return figures



# ---------------------------------------------------------------------------
# Self-contained interactive HTML dashboard
# ---------------------------------------------------------------------------

def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "analysis"


def _dashboard_dataframe_html(
    frame: pd.DataFrame,
    *,
    index: bool = False,
    percent_columns: Sequence[str] = (),
    decimal_columns: Sequence[str] = (),
    integer_columns: Sequence[str] = (),
    max_rows: int | None = None,
) -> str:
    if frame is None or frame.empty:
        return '<div class="empty-state">No data available for this section.</div>'
    table = frame.copy()
    if max_rows is not None:
        table = table.head(max_rows)
    for column in percent_columns:
        if column in table.columns:
            table[column] = table[column].map(
                lambda x: "—" if pd.isna(x) else f"{float(x) * 100:,.2f}%"
            )
    for column in decimal_columns:
        if column in table.columns:
            table[column] = table[column].map(
                lambda x: "—" if pd.isna(x) else f"{float(x):,.3f}"
            )
    for column in integer_columns:
        if column in table.columns:
            table[column] = table[column].map(
                lambda x: "—" if pd.isna(x) else f"{int(round(float(x))):,}"
            )
    table = table.replace([np.inf, -np.inf], np.nan).fillna("—")
    return table.to_html(index=index, classes="data-table", border=0, escape=True)


def _plotly_to_div(figure: Any) -> str:
    import plotly.io as pio

    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def _dashboard_ticker_label(result: AnalysisResult, ticker: str) -> str:
    try:
        row = result.metadata.loc[ticker]
        name = str(row.get("Name", ticker))
        if name and name.upper() != ticker:
            return f"{ticker} — {name}"
    except Exception:
        pass
    return ticker


def _build_executive_verdict(result: AnalysisResult) -> dict[str, str]:
    valid_horizons = [h for h, scenario in result.scenarios.items() if scenario.valid]
    if not valid_horizons or result.asset_metrics_long.empty:
        return {
            "headline": "No valid comparative verdict",
            "classification": "Insufficient common history",
            "detail": "The requested scenarios did not meet the common-history thresholds.",
            "tone": "neutral",
        }

    tickers = list(result.config.tickers)
    wins = result.horizon_wins.copy() if not result.horizon_wins.empty else pd.DataFrame(index=tickers)
    if len(tickers) == 2 and not wins.empty:
        a, b = tickers
        cagr_a = int(wins.loc[a].get("CAGR", 0))
        cagr_b = int(wins.loc[b].get("CAGR", 0))
        sharpe_a = int(wins.loc[a].get("Sharpe Ratio", 0))
        sharpe_b = int(wins.loc[b].get("Sharpe Ratio", 0))
        n = len(valid_horizons)
        if cagr_a > cagr_b and sharpe_a > sharpe_b:
            winner, loser = a, b
            winner_cagr, winner_sharpe = cagr_a, sharpe_a
        elif cagr_b > cagr_a and sharpe_b > sharpe_a:
            winner, loser = b, a
            winner_cagr, winner_sharpe = cagr_b, sharpe_b
        else:
            return {
                "headline": "No stable overall historical winner",
                "classification": "Horizon-sensitive trade-off",
                "detail": (
                    f"{a} and {b} split the central return and risk-adjusted metrics. "
                    "Use the horizon scorecard and downside-risk sections rather than a single ranking."
                ),
                "tone": "neutral",
            }
        dd_wins = int(wins.loc[winner].get("Maximum Drawdown", 0))
        loser_dd = int(wins.loc[loser].get("Maximum Drawdown", 0))
        complete = winner_cagr == n and winner_sharpe == n
        headline = (
            f"{winner} is the stronger historical mathematical performer"
            if complete
            else f"{winner} has the stronger historical mathematical profile"
        )
        classification = "Clear historical advantage" if complete else "Moderate historical advantage"
        detail = (
            f"{winner} led CAGR in {winner_cagr}/{n} valid horizons and Sharpe ratio in "
            f"{winner_sharpe}/{n}. On maximum drawdown, {winner} led {dd_wins}/{n} and "
            f"{loser} led {loser_dd}/{n}. This is a historical scorecard, not a buy recommendation."
        )
        return {"headline": headline, "classification": classification, "detail": detail, "tone": "positive"}

    if not wins.empty:
        central = [c for c in ["CAGR", "Sharpe Ratio", "Sortino Ratio"] if c in wins.columns]
        totals = wins[central].sum(axis=1) if central else wins.sum(axis=1)
        leader = str(totals.idxmax())
        ties = totals[totals == totals.max()].index.tolist()
        if len(ties) == 1:
            return {
                "headline": f"{leader} leads the historical multi-horizon scorecard",
                "classification": "Highest transparent win count",
                "detail": "The headline uses only the displayed horizon-win counts; no hidden composite weighting is applied.",
                "tone": "positive",
            }
    return {
        "headline": "No stable overall historical winner",
        "classification": "Mixed evidence",
        "detail": "Review the metric-level and horizon-level results rather than relying on one ranking.",
        "tone": "neutral",
    }


def _build_cross_metric_figure(result: AnalysisResult) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("CAGR", "Sharpe ratio", "Annualized volatility", "Maximum drawdown"),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )
    specifications = [
        ("CAGR", 1, 1, 100.0, "%"),
        ("Sharpe Ratio", 1, 2, 1.0, ""),
        ("Annualized Volatility", 2, 1, 100.0, "%"),
        ("Maximum Drawdown", 2, 2, 100.0, "%"),
    ]
    for ticker in result.config.tickers:
        subset = result.asset_metrics_long[result.asset_metrics_long["Ticker"] == ticker].sort_values("Horizon (Years)")
        for metric, row, col, scale, suffix in specifications:
            figure.add_trace(
                go.Scatter(
                    x=subset["Horizon (Years)"],
                    y=subset[metric] * scale,
                    mode="lines+markers",
                    name=ticker,
                    legendgroup=ticker,
                    showlegend=(row == 1 and col == 1),
                    hovertemplate=f"{ticker}<br>Horizon: %{{x}}Y<br>{metric}: %{{y:.2f}}{suffix}<extra></extra>",
                ),
                row=row,
                col=col,
            )
    figure.update_xaxes(title_text="Lookback horizon (years)")
    figure.update_yaxes(title_text="Percent", row=1, col=1)
    figure.update_yaxes(title_text="Ratio", row=1, col=2)
    figure.update_yaxes(title_text="Percent", row=2, col=1)
    figure.update_yaxes(title_text="Percent", row=2, col=2)
    figure.update_layout(
        height=760,
        margin=dict(l=50, r=30, t=70, b=50),
        template="plotly_white",
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    return figure


def _build_frontier_selector_figure(result: AnalysisResult) -> Any:
    import plotly.graph_objects as go

    valid = [(h, s) for h, s in sorted(result.scenarios.items()) if s.valid]
    figure = go.Figure()
    trace_horizons: list[int] = []
    for horizon, scenario in valid:
        mc = scenario.monte_carlo
        if len(mc) > result.config.dashboard_monte_carlo_points:
            mc = mc.sample(result.config.dashboard_monte_carlo_points, random_state=result.config.random_seed + horizon)
        figure.add_trace(
            go.Scattergl(
                x=mc["Portfolio Risk"] * 100,
                y=mc["Portfolio Return"] * 100,
                mode="markers",
                marker=dict(size=4, color=mc["Sharpe Ratio"], colorscale="Viridis", opacity=0.35, showscale=True),
                name=f"{horizon}Y Monte Carlo",
                hovertemplate="Risk: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
                visible=(horizon == valid[0][0]),
            )
        )
        trace_horizons.append(horizon)
        if not scenario.frontier.empty:
            figure.add_trace(
                go.Scatter(
                    x=scenario.frontier["Risk"] * 100,
                    y=scenario.frontier["Return"] * 100,
                    mode="lines",
                    line=dict(width=3),
                    name=f"{horizon}Y efficient frontier",
                    visible=(horizon == valid[0][0]),
                )
            )
            trace_horizons.append(horizon)
        for ticker in result.config.tickers:
            metric = scenario.asset_metrics.loc[ticker]
            figure.add_trace(
                go.Scatter(
                    x=[metric["Annualized Volatility"] * 100],
                    y=[metric["Arithmetic Annualized Return"] * 100],
                    mode="markers+text",
                    text=[ticker],
                    textposition="top center",
                    marker=dict(size=11),
                    name=f"{ticker} ({horizon}Y)",
                    visible=(horizon == valid[0][0]),
                )
            )
            trace_horizons.append(horizon)
        for portfolio, label, symbol, size in [
            (scenario.optimized_max_sharpe, "Optimized max Sharpe", "star", 16),
            (scenario.optimized_min_variance, "Minimum variance", "diamond", 12),
        ]:
            if portfolio.get("Success"):
                figure.add_trace(
                    go.Scatter(
                        x=[float(portfolio["Risk"]) * 100],
                        y=[float(portfolio["Return"]) * 100],
                        mode="markers",
                        marker=dict(symbol=symbol, size=size, line=dict(width=1, color="#111827")),
                        name=f"{label} ({horizon}Y)",
                        visible=(horizon == valid[0][0]),
                    )
                )
                trace_horizons.append(horizon)
    buttons = []
    for horizon, _ in valid:
        buttons.append(
            dict(
                label=f"{horizon} years",
                method="update",
                args=[
                    {"visible": [value == horizon for value in trace_horizons]},
                    {"title": f"Efficient Frontier — {horizon}-Year Lookback"},
                ],
            )
        )
    figure.update_layout(
        title=f"Efficient Frontier — {valid[0][0]}-Year Lookback",
        xaxis_title="Annualized volatility (%)",
        yaxis_title="Arithmetic annualized return (%)",
        template="plotly_white",
        height=620,
        margin=dict(l=60, r=30, t=100, b=60),
        updatemenus=[dict(buttons=buttons, direction="down", x=0, y=1.16, xanchor="left", yanchor="top")],
        legend=dict(orientation="h", y=-0.18),
    )
    return figure


def _build_weight_figure(result: AnalysisResult) -> Any:
    import plotly.graph_objects as go

    figure = go.Figure()
    for ticker in result.config.tickers:
        if ticker in result.optimized_weights.columns:
            figure.add_bar(
                x=[f"{int(h)}Y" for h in result.optimized_weights.index],
                y=result.optimized_weights[ticker] * 100,
                name=ticker,
                hovertemplate=f"{ticker}: %{{y:.2f}}%<extra></extra>",
            )
    figure.update_layout(
        barmode="stack",
        title="Optimized Maximum-Sharpe Weights",
        xaxis_title="Lookback horizon",
        yaxis_title="Portfolio weight (%)",
        yaxis_range=[0, 100],
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", y=1.10),
    )
    return figure


def _build_win_figure(result: AnalysisResult) -> Any:
    import plotly.graph_objects as go

    figure = go.Figure()
    if result.horizon_wins.empty:
        return figure
    for ticker in result.horizon_wins.index:
        figure.add_bar(
            x=list(result.horizon_wins.columns),
            y=result.horizon_wins.loc[ticker].astype(float),
            name=str(ticker),
        )
    figure.update_layout(
        barmode="group",
        title="Horizon Win Counts by Metric",
        xaxis_title="Metric",
        yaxis_title="Number of valid horizons won",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", y=1.10),
        margin=dict(b=120),
    )
    figure.update_xaxes(tickangle=-25)
    return figure


def _build_horizon_frontier_figure(result: AnalysisResult, scenario: ScenarioResult) -> Any:
    import plotly.graph_objects as go

    mc = scenario.monte_carlo
    if len(mc) > result.config.dashboard_monte_carlo_points:
        mc = mc.sample(
            result.config.dashboard_monte_carlo_points,
            random_state=result.config.random_seed + scenario.horizon_years,
        )
    figure = go.Figure()
    figure.add_trace(
        go.Scattergl(
            x=mc["Portfolio Risk"] * 100,
            y=mc["Portfolio Return"] * 100,
            mode="markers",
            marker=dict(size=4, color=mc["Sharpe Ratio"], colorscale="Viridis", opacity=0.35, showscale=True),
            name="Monte Carlo portfolios",
            hovertemplate="Risk: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
        )
    )
    if not scenario.frontier.empty:
        figure.add_trace(
            go.Scatter(
                x=scenario.frontier["Risk"] * 100,
                y=scenario.frontier["Return"] * 100,
                mode="lines",
                line=dict(width=3),
                name="Efficient frontier",
            )
        )
    for ticker in result.config.tickers:
        metric = scenario.asset_metrics.loc[ticker]
        figure.add_trace(
            go.Scatter(
                x=[metric["Annualized Volatility"] * 100],
                y=[metric["Arithmetic Annualized Return"] * 100],
                mode="markers+text",
                text=[ticker],
                textposition="top center",
                marker=dict(size=12),
                name=ticker,
            )
        )
    for portfolio, label, symbol, size in [
        (scenario.optimized_max_sharpe, "Optimized max Sharpe", "star", 17),
        (scenario.optimized_min_variance, "Minimum variance", "diamond", 13),
    ]:
        if portfolio.get("Success"):
            figure.add_trace(
                go.Scatter(
                    x=[float(portfolio["Risk"]) * 100],
                    y=[float(portfolio["Return"]) * 100],
                    mode="markers",
                    marker=dict(symbol=symbol, size=size, line=dict(width=1, color="#111827")),
                    name=label,
                )
            )
    figure.update_layout(
        title=f"{scenario.horizon_years}-Year Efficient Frontier",
        xaxis_title="Annualized volatility (%)",
        yaxis_title="Arithmetic annualized return (%)",
        template="plotly_white",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return figure


def _build_horizon_growth_figure(result: AnalysisResult, scenario: ScenarioResult) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Growth of initial investment", "Drawdown"), vertical_spacing=0.12)
    for ticker in result.config.tickers:
        figure.add_trace(
            go.Scatter(x=scenario.wealth.index, y=scenario.wealth[ticker], mode="lines", name=ticker, legendgroup=ticker),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(x=scenario.drawdowns.index, y=scenario.drawdowns[ticker] * 100, mode="lines", name=ticker, legendgroup=ticker, showlegend=False),
            row=2,
            col=1,
        )
    figure.update_yaxes(title_text=f"Value ({result.config.initial_investment:,.0f} start)", row=1, col=1)
    figure.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    figure.update_xaxes(title_text="Date", row=2, col=1)
    figure.update_layout(template="plotly_white", height=680, legend=dict(orientation="h", y=1.08), hovermode="x unified")
    return figure


def _build_rolling_figure(result: AnalysisResult, scenario: ScenarioResult) -> Any | None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sharpe_keys = sorted(
        [key for key in scenario.rolling_metrics if key.startswith("Rolling Sharpe")],
        key=lambda value: int(value.rsplit(" ", 1)[-1]),
    )
    if not sharpe_keys:
        return None
    selected_key = sharpe_keys[-1]
    window = int(selected_key.rsplit(" ", 1)[-1])
    rolling_sharpe = scenario.rolling_metrics[selected_key]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=(f"Rolling Sharpe ({window} trading days)", f"Rolling correlation ({window} trading days)"), vertical_spacing=0.14)
    for ticker in result.config.tickers:
        figure.add_trace(
            go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe[ticker], mode="lines", name=ticker, legendgroup=ticker),
            row=1,
            col=1,
        )
    corr_key = f"Rolling Correlation {window}"
    correlation = scenario.rolling_metrics.get(corr_key)
    if isinstance(correlation, pd.DataFrame) and len(result.config.tickers) >= 2:
        for i, a in enumerate(result.config.tickers):
            for b in result.config.tickers[i + 1 :]:
                try:
                    pair = correlation.xs(a, level=1)[b]
                except Exception:
                    continue
                figure.add_trace(
                    go.Scatter(x=pair.index, y=pair, mode="lines", name=f"{a}/{b}", showlegend=False),
                    row=2,
                    col=1,
                )
    figure.update_yaxes(title_text="Sharpe ratio", row=1, col=1)
    figure.update_yaxes(title_text="Correlation", range=[-1, 1], row=2, col=1)
    figure.update_xaxes(title_text="Date", row=2, col=1)
    figure.update_layout(template="plotly_white", height=650, legend=dict(orientation="h", y=1.08), hovermode="x unified")
    return figure


def _build_walk_forward_figure(scenario: ScenarioResult) -> Any | None:
    import plotly.graph_objects as go

    data = scenario.walk_forward
    if not data or not data.get("Success") or not isinstance(data.get("Wealth"), pd.DataFrame):
        return None
    wealth = data["Wealth"]
    figure = go.Figure()
    for column in wealth.columns:
        figure.add_trace(go.Scatter(x=wealth.index, y=wealth[column], mode="lines", name=column))
    figure.update_layout(
        title=f"Walk-Forward Validation — Training {data.get('Training Days', '—')} Days, Rebalance {data.get('Rebalance Days', '—')} Days",
        xaxis_title="Date",
        yaxis_title="Out-of-sample value",
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", y=1.10),
        hovermode="x unified",
    )
    return figure


def build_html_dashboard(result: AnalysisResult, output_path: str | Path) -> Path:
    """Create one polished, self-contained, interactive HTML report."""
    try:
        import plotly.io as pio
        import plotly.offline as py_offline
    except ImportError as exc:
        raise ImportError("The HTML dashboard requires Plotly. Install it with: pip install plotly") from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chart_specs: dict[str, Any] = {}
    chart_counter = 0

    def register_chart(figure: Any, label: str) -> str:
        nonlocal chart_counter
        chart_counter += 1
        chart_id = f"chart-{_safe_slug(label)}-{chart_counter}"
        chart_specs[chart_id] = json.loads(pio.to_json(figure, pretty=False))
        return f'<div id="{chart_id}" class="plotly-lazy" data-chart-id="{chart_id}"></div>'
    verdict = _build_executive_verdict(result)
    valid_scenarios = [(h, s) for h, s in sorted(result.scenarios.items()) if s.valid]
    horizons_text = ", ".join(f"{h}Y" for h, _ in valid_scenarios) or "None"
    ticker_title = " vs ".join(result.config.tickers)

    scenario_table = result.scenario_status.reset_index()
    if "Coverage (%)" in scenario_table.columns:
        scenario_table["Coverage (%)"] = scenario_table["Coverage (%)"].map(lambda x: "—" if pd.isna(x) else f"{float(x):,.2f}%")
    scenario_html = _dashboard_dataframe_html(
        scenario_table,
        integer_columns=("Observations",),
    )
    metrics_columns = [
        "Horizon (Years)", "Ticker", "CAGR", "Arithmetic Annualized Return", "Annualized Volatility",
        "Sharpe Ratio", "Sortino Ratio", "Maximum Drawdown", "Calmar Ratio", "Ending Value",
    ]
    metrics_table = result.asset_metrics_long[[c for c in metrics_columns if c in result.asset_metrics_long.columns]].copy()
    metrics_html = _dashboard_dataframe_html(
        metrics_table,
        percent_columns=("CAGR", "Arithmetic Annualized Return", "Annualized Volatility", "Maximum Drawdown"),
        decimal_columns=("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Ending Value"),
    )
    portfolio_table = result.optimized_portfolios.copy()
    weight_columns = [c for c in portfolio_table.columns if c.startswith("Weight ")]
    portfolio_html = _dashboard_dataframe_html(
        portfolio_table,
        percent_columns=("Return", "Risk", *weight_columns),
        decimal_columns=("Sharpe Ratio",),
    )
    wins_html = _dashboard_dataframe_html(result.horizon_wins.reset_index(), index=False, integer_columns=tuple(result.horizon_wins.columns))
    stability_html = _dashboard_dataframe_html(
        result.weight_stability.reset_index(),
        percent_columns=tuple(c for c in result.weight_stability.columns if "Weight" in c or "Shift" in c),
        integer_columns=("Material Allocation Count (>1%)",),
    )

    cross_metric_div_exec = register_chart(_build_cross_metric_figure(result), "executive-cross-metrics")
    cross_metric_div_detail = register_chart(_build_cross_metric_figure(result), "detail-cross-metrics")
    frontier_selector_div = register_chart(_build_frontier_selector_figure(result), "frontier-selector") if valid_scenarios else ""
    weight_div_exec = register_chart(_build_weight_figure(result), "executive-weights") if not result.optimized_weights.empty else ""
    weight_div_detail = register_chart(_build_weight_figure(result), "detail-weights") if not result.optimized_weights.empty else ""
    win_div_exec = register_chart(_build_win_figure(result), "executive-wins") if not result.horizon_wins.empty else ""
    win_div_detail = register_chart(_build_win_figure(result), "detail-wins") if not result.horizon_wins.empty else ""

    horizon_buttons: list[str] = []
    horizon_panels: list[str] = []
    for position, (horizon, scenario) in enumerate(valid_scenarios):
        active = " active" if position == 0 else ""
        horizon_buttons.append(
            f'<button class="horizon-button{active}" onclick="showHorizon(\'horizon-{horizon}\', this)">{horizon} years</button>'
        )
        asset = scenario.asset_metrics.reset_index().rename(columns={"index": "Ticker"})
        key_columns = [
            "Ticker", "CAGR", "Arithmetic Annualized Return", "Annualized Volatility", "Sharpe Ratio",
            "Sortino Ratio", "Maximum Drawdown", "Calmar Ratio", "Historical VaR 95% (Daily Loss)",
            "Historical CVaR 95% (Daily Loss)",
        ]
        asset_html = _dashboard_dataframe_html(
            asset[[c for c in key_columns if c in asset.columns]],
            percent_columns=("CAGR", "Arithmetic Annualized Return", "Annualized Volatility", "Maximum Drawdown", "Historical VaR 95% (Daily Loss)", "Historical CVaR 95% (Daily Loss)"),
            decimal_columns=("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"),
        )
        optimized_rows = []
        for label, portfolio in [
            ("Optimized max Sharpe", scenario.optimized_max_sharpe),
            ("Optimized minimum variance", scenario.optimized_min_variance),
            ("Monte Carlo max Sharpe", scenario.monte_carlo_max_sharpe),
            ("Monte Carlo minimum volatility", scenario.monte_carlo_min_volatility),
        ]:
            if not portfolio:
                continue
            row = {"Approach": label, "Return": portfolio.get("Return"), "Risk": portfolio.get("Risk"), "Sharpe Ratio": portfolio.get("Sharpe Ratio")}
            weights = portfolio.get("Weights", {})
            for ticker in result.config.tickers:
                row[f"Weight {ticker}"] = weights.get(ticker, np.nan) if isinstance(weights, Mapping) else np.nan
            optimized_rows.append(row)
        optimized_html = _dashboard_dataframe_html(
            pd.DataFrame(optimized_rows),
            percent_columns=("Return", "Risk", *[f"Weight {t}" for t in result.config.tickers]),
            decimal_columns=("Sharpe Ratio",),
        )
        bootstrap_table = scenario.bootstrap_summary.copy()
        if not bootstrap_table.empty:
            for column_name in ("Bootstrap Median", "CI Lower", "CI Upper"):
                if column_name in bootstrap_table.columns:
                    bootstrap_table[column_name] = bootstrap_table[column_name].astype(object)
            for row_index, row_value in bootstrap_table.iterrows():
                metric_name = str(row_value.get("Metric", ""))
                for column_name in ("Bootstrap Median", "CI Lower", "CI Upper"):
                    value = bootstrap_table.at[row_index, column_name]
                    if pd.isna(value):
                        bootstrap_table.at[row_index, column_name] = "—"
                    elif metric_name in {"CAGR", "Annualized Volatility"}:
                        bootstrap_table.at[row_index, column_name] = f"{float(value) * 100:,.2f}%"
                    else:
                        bootstrap_table.at[row_index, column_name] = f"{float(value):,.3f}"
        bootstrap_html = _dashboard_dataframe_html(
            bootstrap_table,
            integer_columns=("Samples", "Block Size"),
        )
        pairwise_html = _dashboard_dataframe_html(
            scenario.pairwise_bootstrap,
            percent_columns=("P(Sharpe A > Sharpe B)",),
            decimal_columns=("Median Sharpe Difference", "CI Lower", "CI Upper"),
        )
        walk_forward = scenario.walk_forward
        wf_summary_html = (
            _dashboard_dataframe_html(
                walk_forward.get("Summary", pd.DataFrame()).reset_index(),
                percent_columns=("CAGR", "Annualized Return", "Annualized Volatility", "Maximum Drawdown"),
                decimal_columns=("Sharpe Ratio",),
            )
            if walk_forward and walk_forward.get("Success")
            else f'<div class="empty-state">{html.escape(str(walk_forward.get("Message", "Walk-forward result unavailable."))) if walk_forward else "Walk-forward result unavailable."}</div>'
        )
        rolling_figure = _build_rolling_figure(result, scenario)
        wf_figure = _build_walk_forward_figure(scenario)
        horizon_panels.append(
            f"""
            <div id="horizon-{horizon}" class="horizon-panel{active}">
              <div class="section-heading"><div><span class="eyebrow">{horizon}-YEAR SCENARIO</span><h2>Detailed horizon analysis</h2></div><div class="status-pill">{html.escape(scenario.status)}</div></div>
              <div class="kpi-grid compact">
                <div class="kpi"><span>Common observations</span><strong>{scenario.observations:,}</strong></div>
                <div class="kpi"><span>Actual period</span><strong>{scenario.actual_start.date() if scenario.actual_start is not None else '—'} → {scenario.actual_end.date() if scenario.actual_end is not None else '—'}</strong></div>
                <div class="kpi"><span>Calendar coverage</span><strong>{scenario.coverage_ratio * 100:.1f}%</strong></div>
                <div class="kpi"><span>Risk-free rate</span><strong>{risk_free_rate_for_horizon(result.config.risk_free_rate, horizon) * 100:.2f}%</strong></div>
              </div>
              <div class="chart-card">{register_chart(_build_horizon_frontier_figure(result, scenario), f"{horizon}Y-frontier")}</div>
              <div class="chart-card">{register_chart(_build_horizon_growth_figure(result, scenario), f"{horizon}Y-growth")}</div>
              <div class="two-column">
                <div class="table-card"><h3>Asset scorecard</h3>{asset_html}</div>
                <div class="table-card"><h3>Portfolio solutions</h3>{optimized_html}</div>
              </div>
              <div class="chart-card">{register_chart(rolling_figure, f"{horizon}Y-rolling") if rolling_figure is not None else '<div class="empty-state">No feasible rolling window for this horizon.</div>'}</div>
              <div class="two-column">
                <div class="table-card"><h3>Moving-block bootstrap</h3>{bootstrap_html}</div>
                <div class="table-card"><h3>Pairwise uncertainty interpretation</h3>{pairwise_html}</div>
              </div>
              <div class="chart-card">{register_chart(wf_figure, f"{horizon}Y-walk-forward") if wf_figure is not None else '<div class="empty-state">Walk-forward chart unavailable for this scenario.</div>'}</div>
              <div class="table-card"><h3>Walk-forward validation summary</h3>{wf_summary_html}</div>
            </div>
            """
        )

    warnings_unique = list(dict.fromkeys(str(w) for w in result.warnings if str(w).strip()))
    warnings_html = "".join(f"<li>{html.escape(w)}</li>" for w in warnings_unique) or "<li>No material warnings were recorded.</li>"
    interpretation_html = "".join(f"<li>{html.escape(line)}</li>" for line in result.interpretation)
    metadata_html = _dashboard_dataframe_html(result.metadata.reset_index(), index=False)
    quality_table = result.data_quality.reset_index()
    if "Missing (%)" in quality_table.columns:
        quality_table["Missing (%)"] = quality_table["Missing (%)"].map(lambda x: "—" if pd.isna(x) else f"{float(x):,.2f}%")
    quality_html = _dashboard_dataframe_html(quality_table, index=False)
    fx_html = _dashboard_dataframe_html(result.fx_report.reset_index(), index=False) if not result.fx_report.empty else '<div class="empty-state">No historical FX conversion was required.</div>'

    chart_specs_json = json.dumps(chart_specs, separators=(",", ":")).replace("</", "<\\/")
    plotly_js = py_offline.get_plotlyjs()
    generated = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Efficient Frontier Dashboard — {html.escape(ticker_title)}</title>
<script>{plotly_js}</script>
<style>
:root{{--ink:#162033;--muted:#64748b;--line:#dbe3ee;--surface:#ffffff;--canvas:#f3f6fb;--nav:#101827;--accent:#2563eb;--accent2:#0f766e;--good:#047857;--warn:#b45309;--shadow:0 12px 32px rgba(15,23,42,.08)}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--canvas);color:var(--ink)}}
.app{{display:grid;grid-template-columns:260px minmax(0,1fr);min-height:100vh}}aside{{position:sticky;top:0;height:100vh;background:var(--nav);color:#fff;padding:26px 18px;overflow:auto}}.brand{{padding:0 10px 24px;border-bottom:1px solid rgba(255,255,255,.12)}}.brand small{{display:block;color:#93c5fd;letter-spacing:.14em;font-weight:700}}.brand h1{{font-size:20px;line-height:1.25;margin:8px 0}}.brand p{{font-size:12px;color:#a8b3c7;line-height:1.5}}nav{{display:grid;gap:8px;margin-top:22px}}.nav-button{{border:0;background:transparent;color:#cbd5e1;text-align:left;padding:12px 14px;border-radius:10px;font-size:14px;cursor:pointer}}.nav-button:hover,.nav-button.active{{background:#1e293b;color:#fff}}main{{min-width:0;padding:28px 34px 60px}}.panel{{display:none;animation:fade .18s ease}}.panel.active{{display:block}}@keyframes fade{{from{{opacity:.4;transform:translateY(3px)}}to{{opacity:1;transform:none}}}}
.topbar{{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;margin-bottom:24px}}.topbar h1{{font-size:30px;margin:4px 0 6px}}.eyebrow{{font-size:11px;font-weight:800;letter-spacing:.16em;color:var(--accent)}}.subtle{{color:var(--muted);font-size:14px}}.status-pill{{display:inline-flex;align-items:center;padding:8px 12px;border-radius:999px;background:#dcfce7;color:#166534;font-size:12px;font-weight:800;white-space:nowrap}}
.verdict{{background:linear-gradient(135deg,#0f172a,#1e3a8a);color:#fff;border-radius:20px;padding:28px;box-shadow:var(--shadow);margin-bottom:22px}}.verdict .label{{font-size:12px;letter-spacing:.14em;color:#bfdbfe;font-weight:800}}.verdict h2{{font-size:29px;margin:8px 0}}.verdict p{{color:#dbeafe;line-height:1.65;margin:0;max-width:1000px}}.verdict-badge{{display:inline-block;margin-top:16px;padding:8px 12px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18);border-radius:999px;font-size:12px;font-weight:800}}
.kpi-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:18px 0 24px}}.kpi-grid.compact{{grid-template-columns:repeat(4,minmax(0,1fr))}}.kpi{{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:17px;box-shadow:0 6px 18px rgba(15,23,42,.04)}}.kpi span{{display:block;color:var(--muted);font-size:12px;margin-bottom:8px}}.kpi strong{{font-size:18px;line-height:1.25}}
.section-heading{{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;margin:4px 0 16px}}.section-heading h2{{margin:5px 0;font-size:24px}}.chart-card,.table-card{{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:16px;box-shadow:0 8px 24px rgba(15,23,42,.05);margin-bottom:18px}}.chart-card{{overflow:hidden}}.table-card{{overflow:auto}}.plotly-lazy{{width:100%;min-height:440px}}.table-card h3{{margin:2px 0 14px;font-size:17px}}.two-column{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}.table-wrap{{overflow:auto}}
.data-table{{width:100%;border-collapse:separate;border-spacing:0;font-size:12px;white-space:nowrap}}.data-table th{{position:sticky;top:0;background:#eef3f9;color:#334155;text-align:left;padding:10px;border-bottom:1px solid var(--line);z-index:1}}.data-table td{{padding:9px 10px;border-bottom:1px solid #edf1f6}}.data-table tr:hover td{{background:#f8fafc}}.empty-state{{padding:28px;text-align:center;color:var(--muted);background:#f8fafc;border-radius:12px}}
.horizon-toolbar{{display:flex;flex-wrap:wrap;gap:9px;margin-bottom:18px}}.horizon-button{{border:1px solid var(--line);background:#fff;padding:10px 15px;border-radius:999px;cursor:pointer;font-weight:700;color:#475569}}.horizon-button.active,.horizon-button:hover{{background:var(--accent);border-color:var(--accent);color:#fff}}.horizon-panel{{display:none}}.horizon-panel.active{{display:block}}details{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-bottom:14px}}summary{{cursor:pointer;font-weight:800}}ul.interpretation{{line-height:1.7;color:#334155}}
.footer-note{{margin-top:28px;padding:18px;border-left:4px solid var(--warn);background:#fff7ed;border-radius:8px;color:#7c2d12;font-size:13px;line-height:1.6}}
@media(max-width:1050px){{.app{{grid-template-columns:1fr}}aside{{position:relative;height:auto}}nav{{grid-template-columns:repeat(4,minmax(0,1fr))}}main{{padding:22px}}.kpi-grid,.kpi-grid.compact{{grid-template-columns:repeat(2,minmax(0,1fr))}}.two-column{{grid-template-columns:1fr}}}}@media(max-width:650px){{nav{{grid-template-columns:1fr 1fr}}.kpi-grid,.kpi-grid.compact{{grid-template-columns:1fr}}.topbar{{display:block}}main{{padding:16px}}}}
</style>
</head>
<body>
<div class="app">
<aside>
  <div class="brand"><small>QUANTITATIVE COMPARATOR</small><h1>{html.escape(ticker_title)}</h1><p>Interactive multi-horizon efficient-frontier report. Generated {generated}.</p></div>
  <nav>
    <button class="nav-button active" onclick="showSection('executive',this)">Executive verdict</button>
    <button class="nav-button" onclick="showSection('cross-horizon',this)">Cross-horizon</button>
    <button class="nav-button" onclick="showSection('horizon-detail',this)">Horizon details</button>
    <button class="nav-button" onclick="showSection('tables',this)">Tables</button>
    <button class="nav-button" onclick="showSection('uncertainty',this)">Interpretation</button>
    <button class="nav-button" onclick="showSection('data-methods',this)">Data & methods</button>
  </nav>
</aside>
<main>
<section id="executive" class="panel active">
  <div class="topbar"><div><span class="eyebrow">EXECUTIVE DASHBOARD</span><h1>{html.escape(ticker_title)}</h1><div class="subtle">Lookbacks: {html.escape(horizons_text)} · Covariance: {html.escape(result.config.covariance_method.replace('_',' ').title())}</div></div><div class="status-pill">Analysis complete</div></div>
  <div class="verdict"><div class="label">HISTORICAL MATHEMATICAL VERDICT</div><h2>{html.escape(verdict['headline'])}</h2><p>{html.escape(verdict['detail'])}</p><span class="verdict-badge">{html.escape(verdict['classification'])}</span></div>
  <div class="kpi-grid">
    <div class="kpi"><span>Tickers compared</span><strong>{len(result.config.tickers)}</strong></div>
    <div class="kpi"><span>Valid horizons</span><strong>{len(valid_scenarios)}</strong></div>
    <div class="kpi"><span>Monte Carlo portfolios per horizon</span><strong>{result.config.num_portfolios:,}</strong></div>
    <div class="kpi"><span>Uncertainty framework</span><strong>Bootstrap + rolling + walk-forward</strong></div>
  </div>
  <div class="chart-card">{cross_metric_div_exec}</div>
  <div class="two-column"><div class="chart-card">{win_div_exec}</div><div class="chart-card">{weight_div_exec}</div></div>
  <div class="footer-note">This report ranks historical mathematical outcomes only. It does not evaluate valuation, future earnings, competitive position, macroeconomics, taxes or suitability for purchase.</div>
</section>
<section id="cross-horizon" class="panel">
  <div class="section-heading"><div><span class="eyebrow">ROBUSTNESS ACROSS LOOKBACKS</span><h2>Cross-horizon comparison</h2></div></div>
  <div class="chart-card">{frontier_selector_div}</div>
  <div class="chart-card">{cross_metric_div_detail}</div>
  <div class="two-column"><div class="chart-card">{weight_div_detail}</div><div class="chart-card">{win_div_detail}</div></div>
  <div class="table-card"><h3>Weight stability</h3>{stability_html}</div>
</section>
<section id="horizon-detail" class="panel">
  <div class="section-heading"><div><span class="eyebrow">SCENARIO EXPLORER</span><h2>Select one lookback period</h2></div></div>
  <div class="horizon-toolbar">{''.join(horizon_buttons)}</div>
  {''.join(horizon_panels)}
</section>
<section id="tables" class="panel">
  <div class="section-heading"><div><span class="eyebrow">NUMERICAL OUTPUT</span><h2>Consolidated tables</h2></div></div>
  <div class="table-card"><h3>Scenario status</h3>{scenario_html}</div>
  <div class="table-card"><h3>Asset metrics</h3>{metrics_html}</div>
  <div class="table-card"><h3>Portfolio optimization summary</h3>{portfolio_html}</div>
  <div class="table-card"><h3>Horizon wins</h3>{wins_html}</div>
</section>
<section id="uncertainty" class="panel">
  <div class="section-heading"><div><span class="eyebrow">INTERPRETATION LAYER</span><h2>What the analysis says</h2></div></div>
  <div class="table-card"><ul class="interpretation">{interpretation_html}</ul></div>
  <details open><summary>Recorded warnings</summary><ul class="interpretation">{warnings_html}</ul></details>
  <div class="footer-note">A higher historical Sharpe or CAGR does not establish future superiority. Bootstrap and walk-forward results reduce false confidence but do not remove model risk.</div>
</section>
<section id="data-methods" class="panel">
  <div class="section-heading"><div><span class="eyebrow">AUDIT TRAIL</span><h2>Data coverage and methodology</h2></div></div>
  <div class="table-card"><h3>Metadata</h3>{metadata_html}</div>
  <div class="table-card"><h3>Data quality</h3>{quality_html}</div>
  <div class="table-card"><h3>FX treatment</h3>{fx_html}</div>
  <details><summary>Methodology summary</summary><ul class="interpretation"><li>Arithmetic daily returns are annualized for expected-return, covariance and Sharpe calculations.</li><li>CAGR and cumulative return are reported separately from arithmetic expected return.</li><li>Every horizon uses common dates across all securities.</li><li>Maximum-Sharpe and minimum-variance portfolios are solved under the selected weight bounds.</li><li>Moving-block bootstrap, rolling metrics and adaptive walk-forward validation are calculated automatically.</li><li>The HTML uses a representative Monte Carlo subsample for browser performance; optimization uses the full simulation set.</li></ul></details>
</section>
</main>
</div>
<script>
const DASHBOARD_CHARTS = {chart_specs_json};
const RENDERED_CHARTS = new Set();
const PLOT_CONFIG = {{responsive:true,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d']}};
function renderChart(element){{
  const id=element.dataset.chartId;
  if(!id || RENDERED_CHARTS.has(id) || !DASHBOARD_CHARTS[id]) return;
  const spec=DASHBOARD_CHARTS[id];
  Plotly.newPlot(id,spec.data,spec.layout,PLOT_CONFIG);
  RENDERED_CHARTS.add(id);
}}
function renderVisibleCharts(root){{
  if(!root) return;
  root.querySelectorAll('.plotly-lazy').forEach(element=>{{if(element.offsetParent!==null) renderChart(element);}});
}}
function showSection(id,button){{
  document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));
  const panel=document.getElementById(id);panel.classList.add('active');
  document.querySelectorAll('.nav-button').forEach(x=>x.classList.remove('active'));button.classList.add('active');
  window.scrollTo({{top:0,behavior:'smooth'}});
  setTimeout(()=>{{renderVisibleCharts(panel);window.dispatchEvent(new Event('resize'));}},80);
}}
function showHorizon(id,button){{
  document.querySelectorAll('.horizon-panel').forEach(x=>x.classList.remove('active'));
  const panel=document.getElementById(id);panel.classList.add('active');
  document.querySelectorAll('.horizon-button').forEach(x=>x.classList.remove('active'));button.classList.add('active');
  setTimeout(()=>{{renderVisibleCharts(panel);window.dispatchEvent(new Event('resize'));}},80);
}}
document.addEventListener('DOMContentLoaded',()=>renderVisibleCharts(document.querySelector('.panel.active')));
</script>
</body>
</html>"""
    path.write_text(document, encoding="utf-8")
    return path

# ---------------------------------------------------------------------------
# Export and display
# ---------------------------------------------------------------------------

def export_analysis(result: AnalysisResult) -> dict[str, str]:
    """Export the full analysis and one self-contained interactive HTML dashboard."""
    output = Path(result.config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    comparison_slug = _safe_slug("_vs_".join(result.config.tickers))

    excel_path = output / f"Efficient_Frontier_Analysis_{comparison_slug}.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        result.metadata.to_excel(writer, sheet_name="Metadata")
        result.data_quality.to_excel(writer, sheet_name="Data Quality")
        if not result.fx_report.empty:
            result.fx_report.to_excel(writer, sheet_name="FX Report")
        result.scenario_status.to_excel(writer, sheet_name="Scenario Status")
        if not result.asset_metrics_long.empty:
            result.asset_metrics_long.to_excel(writer, sheet_name="Asset Metrics", index=False)
        if not result.ranking_matrix.empty:
            result.ranking_matrix.to_excel(writer, sheet_name="Rankings", index=False)
        if not result.horizon_wins.empty:
            result.horizon_wins.to_excel(writer, sheet_name="Horizon Wins")
        if not result.optimized_weights.empty:
            result.optimized_weights.to_excel(writer, sheet_name="Optimized Weights")
        if not result.weight_stability.empty:
            result.weight_stability.to_excel(writer, sheet_name="Weight Stability")
        if not result.optimized_portfolios.empty:
            result.optimized_portfolios.to_excel(writer, sheet_name="Portfolio Summary", index=False)
        for horizon, scenario in result.scenarios.items():
            if not scenario.valid:
                continue
            scenario.covariance.to_excel(writer, sheet_name=f"Covariance {horizon}Y")
            scenario.correlation.to_excel(writer, sheet_name=f"Correlation {horizon}Y")
            scenario.coverage_report.to_excel(writer, sheet_name=f"Coverage {horizon}Y")
            if not scenario.bootstrap_summary.empty:
                scenario.bootstrap_summary.to_excel(writer, sheet_name=f"Bootstrap {horizon}Y", index=False)
            if not scenario.pairwise_bootstrap.empty:
                scenario.pairwise_bootstrap.to_excel(writer, sheet_name=f"Pairwise {horizon}Y", index=False)
            walk_forward = scenario.walk_forward
            if walk_forward and walk_forward.get("Success"):
                walk_forward["Summary"].to_excel(writer, sheet_name=f"Walk Forward {horizon}Y")
                walk_forward["Weights"].to_excel(writer, sheet_name=f"WF Weights {horizon}Y")
    paths["excel"] = str(excel_path)

    csv_dir = output / "csv"
    csv_dir.mkdir(exist_ok=True)
    csv_tables = {
        "scenario_status.csv": result.scenario_status.reset_index(),
        "asset_metrics.csv": result.asset_metrics_long,
        "rankings.csv": result.ranking_matrix,
        "horizon_wins.csv": result.horizon_wins.reset_index() if not result.horizon_wins.empty else pd.DataFrame(),
        "optimized_weights.csv": result.optimized_weights.reset_index() if not result.optimized_weights.empty else pd.DataFrame(),
        "weight_stability.csv": result.weight_stability.reset_index() if not result.weight_stability.empty else pd.DataFrame(),
        "optimized_portfolios.csv": result.optimized_portfolios,
    }
    for filename, table in csv_tables.items():
        if not table.empty:
            table.to_csv(csv_dir / filename, index=False)
    if result.config.export_simulations:
        for horizon, scenario in result.scenarios.items():
            if scenario.valid:
                scenario.monte_carlo.to_csv(csv_dir / f"monte_carlo_{horizon}Y.csv", index=False)
    paths["csv_directory"] = str(csv_dir)

    summary_path = output / f"analysis_summary_{comparison_slug}.json"
    scenario_details: dict[str, Any] = {}
    for horizon, scenario in result.scenarios.items():
        scenario_details[str(horizon)] = {
            "status": scenario.status,
            "requested_start": scenario.requested_start,
            "actual_start": scenario.actual_start,
            "actual_end": scenario.actual_end,
            "coverage_ratio": scenario.coverage_ratio,
            "observations": scenario.observations,
            "optimized_max_sharpe": scenario.optimized_max_sharpe,
            "optimized_min_variance": scenario.optimized_min_variance,
            "pairwise_bootstrap": scenario.pairwise_bootstrap.to_dict(orient="records"),
            "walk_forward_success": bool(scenario.walk_forward.get("Success")) if scenario.walk_forward else False,
        }
    summary = {
        "config": _json_safe(asdict(result.config)),
        "scenario_status": _json_safe(result.scenario_status.reset_index().to_dict(orient="records")),
        "scenario_details": _json_safe(scenario_details),
        "dominance_assessment": result.dominance_assessment,
        "interpretation": result.interpretation,
        "warnings": result.warnings,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["json"] = str(summary_path)

    html_path = output / f"Efficient_Frontier_Dashboard_{comparison_slug}.html"
    build_html_dashboard(result, html_path)
    paths["html_dashboard"] = str(html_path)

    if result.config.save_charts:
        chart_dir = output / "charts"
        chart_dir.mkdir(exist_ok=True)
        figures = create_all_visualizations(result, show=False)
        for name, figure in figures.items():
            figure.savefig(chart_dir / f"{name}.png", dpi=180, bbox_inches="tight")
            plt.close(figure)
        paths["charts_directory"] = str(chart_dir)

    zip_path = output / f"Efficient_Frontier_Package_{comparison_slug}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in [html_path, excel_path, summary_path]:
            archive.write(file_path, arcname=file_path.name)
        for csv_path in sorted(csv_dir.glob("*.csv")):
            archive.write(csv_path, arcname=f"csv/{csv_path.name}")
        chart_dir_value = paths.get("charts_directory")
        if chart_dir_value:
            chart_dir = Path(chart_dir_value)
            for chart_path in sorted(chart_dir.glob("*.png")):
                archive.write(chart_path, arcname=f"charts/{chart_path.name}")
    paths["package_zip"] = str(zip_path)
    return paths


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def display_analysis(result: AnalysisResult, include_plots: bool = True) -> None:
    try:
        from IPython.display import display
    except ImportError:
        display = print

    print("\nSCENARIO STATUS")
    display(result.scenario_status)
    if not result.asset_metrics_long.empty:
        percent_columns = [
            "Cumulative Return",
            "CAGR",
            "Arithmetic Annualized Return",
            "Annualized Volatility",
            "Downside Deviation",
            "Maximum Drawdown",
            "Best Daily Return",
            "Worst Daily Return",
        ]
        table = result.asset_metrics_long.copy()
        for column in percent_columns:
            if column in table:
                table[column] = table[column] * 100
        print("\nASSET METRICS (percentage columns shown as percentage points)")
        display(table)
    if not result.optimized_portfolios.empty:
        print("\nPORTFOLIO OPTIMIZATION SUMMARY")
        display(result.optimized_portfolios)
    if not result.horizon_wins.empty:
        print("\nHORIZON WIN COUNTS")
        display(result.horizon_wins)
    if not result.weight_stability.empty:
        print("\nOPTIMIZED WEIGHT STABILITY")
        display(result.weight_stability)
    print("\nINTERPRETATION")
    for line in result.interpretation:
        print(f"- {line}")
    if result.warnings:
        print("\nWARNINGS")
        for warning in dict.fromkeys(result.warnings):
            print(f"- {warning}")
    if result.export_paths:
        print("\nEXPORTS")
        for label, path in result.export_paths.items():
            print(f"- {label}: {path}")
    if include_plots:
        create_all_visualizations(result)


# ---------------------------------------------------------------------------
# Interactive entry point
# ---------------------------------------------------------------------------

def _prompt_choice(
    prompt: str,
    aliases: Mapping[str, str],
    default_alias: str,
    display_options: str,
) -> str:
    """Accept one-letter shortcuts and their full-word equivalents."""
    normalized_aliases = {str(key).strip().lower(): value for key, value in aliases.items()}
    default_key = default_alias.strip().lower()
    if default_key not in normalized_aliases:
        raise ValueError("default_alias must exist in aliases.")
    while True:
        raw = input(f"{prompt} [{display_options}] (default {default_alias.upper()}): ").strip().lower()
        key = raw or default_key
        if key in normalized_aliases:
            return normalized_aliases[key]
        print(f"Invalid choice. Enter one of: {display_options}.")


def _prompt_float(prompt: str, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    while True:
        raw = input(f"{prompt} (default {default}): ").strip()
        try:
            value = default if not raw else float(raw)
            if minimum is not None and value < minimum:
                raise ValueError
            if maximum is not None and value > maximum:
                raise ValueError
            return value
        except ValueError:
            print("Enter a valid numeric value within the stated range.")


def _prompt_int(prompt: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(f"{prompt} (default {default}): ").strip()
        try:
            value = default if not raw else int(raw)
            if value < minimum:
                raise ValueError
            return value
        except ValueError:
            print(f"Enter an integer of at least {minimum}.")


def get_user_configuration() -> AnalysisConfig:
    """Minimal-input Google Colab configuration flow."""
    while True:
        tickers = tuple(t.strip().upper() for t in input("Tickers, separated by commas: ").split(",") if t.strip())
        if 2 <= len(tickers) <= 5 and len(set(tickers)) == len(tickers):
            break
        print("Enter 2–5 distinct, non-empty tickers.")

    horizon_mode = _prompt_choice(
        "Single or multiple lookback horizons?",
        {"s": "single", "single": "single", "m": "multiple", "multiple": "multiple"},
        "m",
        "S/M",
    )
    if horizon_mode == "single":
        horizons = (_prompt_int("Lookback years", 5),)
    else:
        while True:
            raw = input("Lookback years, comma-separated (Enter = 1,3,5,10): ")
            try:
                horizons = parse_horizons(raw)
                break
            except ValueError as exc:
                print(exc)

    rf_mode = _prompt_choice(
        "Risk-free-rate mode: fixed, horizon-specific, or zero?",
        {"f": "fixed", "fixed": "fixed", "h": "horizon", "horizon": "horizon", "z": "zero", "zero": "zero"},
        "f",
        "F/H/Z",
    )
    if rf_mode == "zero":
        risk_free: float | dict[int, float] = 0.0
    elif rf_mode == "horizon":
        risk_free = {
            horizon: _prompt_float(f"Risk-free rate for {horizon}Y (%)", 3.0, -99.0, 100.0) / 100.0
            for horizon in horizons
        }
    else:
        risk_free = _prompt_float("Annual risk-free rate (%)", 3.0, -99.0, 100.0) / 100.0

    num_portfolios = _prompt_int("Monte Carlo portfolios", 20_000, 1_000)
    max_weight_pct = _prompt_float(
        "Maximum allocation per ticker (%)",
        100.0,
        100.0 / len(tickers),
        100.0,
    )
    covariance_method = _prompt_choice(
        "Covariance estimator: sample or Ledoit-Wolf?",
        {
            "s": "sample",
            "sample": "sample",
            "l": "ledoit_wolf",
            "lw": "ledoit_wolf",
            "ledoit": "ledoit_wolf",
            "ledoit_wolf": "ledoit_wolf",
            "ledoit-wolf": "ledoit_wolf",
        },
        "s",
        "S/L",
    )

    metadata = fetch_metadata(tickers)
    known_currencies = sorted(set(metadata["Currency"].dropna()))
    currency_mode = "reject"
    base_currency = None
    if len(known_currencies) > 1:
        currency_mode = _prompt_choice(
            "Mixed currencies: convert, local-currency comparison, or reject?",
            {
                "c": "convert", "convert": "convert",
                "l": "local", "local": "local",
                "r": "reject", "reject": "reject",
            },
            "c",
            "C/L/R",
        )
        if currency_mode == "convert":
            base_currency = input("Base currency code (Enter = USD): ").strip().upper() or "USD"
    elif len(known_currencies) == 1:
        base_currency = known_currencies[0]

    print("\nAutomatic modules: moving-block bootstrap, rolling metrics, adaptive walk-forward validation, Excel/CSV/JSON export, and interactive HTML dashboard.")
    return AnalysisConfig(
        tickers=tickers,
        horizons=horizons,
        risk_free_rate=risk_free,
        num_portfolios=num_portfolios,
        max_weight=max_weight_pct / 100.0,
        covariance_method=covariance_method,
        currency_mode=currency_mode,
        base_currency=base_currency,
        bootstrap_samples=500,
        enable_rolling=True,
        enable_walk_forward=True,
        export_results=True,
        save_charts=False,
        show_charts=False,
        output_dir="efficient_frontier_output",
        auto_download_html_in_colab=True,
    )


def _display_colab_completion(result: AnalysisResult) -> None:
    verdict = _build_executive_verdict(result)
    html_path = result.export_paths.get("html_dashboard", "")
    zip_path = result.export_paths.get("package_zip", "")
    try:
        from IPython.display import HTML, display

        links = []
        for label, path_value in [("Open/download HTML dashboard", html_path), ("Download complete ZIP package", zip_path)]:
            if path_value:
                relative = Path(path_value).as_posix()
                links.append(f'<a class="download-button" href="/files/{html.escape(relative)}" download>{html.escape(label)}</a>')
        display(
            HTML(
                f"""<div style="font-family:system-ui;border:1px solid #dbe3ee;border-radius:16px;padding:20px;background:#fff;box-shadow:0 8px 24px rgba(15,23,42,.08)">
                <div style="font-size:11px;font-weight:800;letter-spacing:.14em;color:#2563eb">ANALYSIS COMPLETE</div>
                <h2 style="margin:8px 0;color:#162033">{html.escape(verdict['headline'])}</h2>
                <p style="color:#64748b;line-height:1.6">{html.escape(verdict['detail'])}</p>
                <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px">{''.join(links)}</div>
                <style>.download-button{{display:inline-block;padding:11px 15px;background:#2563eb;color:white!important;text-decoration:none;border-radius:10px;font-weight:700}}</style>
                </div>"""
            )
        )
    except Exception:
        print(f"Analysis complete: {verdict['headline']}")
        for label, path_value in result.export_paths.items():
            print(f"- {label}: {path_value}")


def _trigger_colab_html_download(result: AnalysisResult) -> None:
    if not result.config.auto_download_html_in_colab:
        return
    html_path = result.export_paths.get("html_dashboard")
    if not html_path:
        return
    try:
        from google.colab import files

        files.download(html_path)
    except Exception:
        pass


def interactive_main(auto_download_html: bool | None = None) -> AnalysisResult:
    config = get_user_configuration()
    if auto_download_html is not None:
        config.auto_download_html_in_colab = bool(auto_download_html)
    result = run_analysis(config)
    _display_colab_completion(result)
    _trigger_colab_html_download(result)
    return result

if __name__ == "__main__":
    print("This module is the calculation engine. Run streamlit_app.py with Streamlit for the web interface.")
