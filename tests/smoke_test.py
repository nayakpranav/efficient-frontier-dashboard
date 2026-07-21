"""Network-free smoke test for the calculation engine and exporters."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_engine as engine


def main() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2016-01-01", "2026-01-01")
    returns = rng.multivariate_normal(
        mean=[0.00035, 0.00028, 0.00031],
        cov=[[0.00015, 0.00008, 0.00007], [0.00008, 0.00012, 0.00006], [0.00007, 0.00006, 0.00010]],
        size=len(dates),
    )
    prices = pd.DataFrame((1 + returns).cumprod(axis=0) * 100, index=dates, columns=["AAA", "BBB", "CCC"])
    temp = tempfile.mkdtemp(prefix="frontier_smoke_")
    try:
        cfg = engine.AnalysisConfig(
            tickers=["AAA", "BBB", "CCC"],
            horizons=[1, 3, 5],
            risk_free_rate=0.02,
            num_portfolios=2_000,
            frontier_points=25,
            covariance_method="ledoit_wolf",
            currency_mode="local",
            bootstrap_samples=50,
            enable_rolling=True,
            enable_walk_forward=True,
            export_results=True,
            output_dir=temp,
            dashboard_monte_carlo_points=1_000,
        )
        metadata = pd.DataFrame(
            {"Name": ["Synthetic A", "Synthetic B", "Synthetic C"], "Currency": ["USD", "USD", "USD"]},
            index=["AAA", "BBB", "CCC"],
        )
        result = engine.analyze_prices(prices, cfg, metadata=metadata)
        assert result.scenarios
        assert any(s.valid for s in result.scenarios.values())
        assert result.export_paths
        for key in ["html_dashboard", "excel", "json", "package_zip"]:
            path = Path(result.export_paths[key])
            assert path.exists() and path.stat().st_size > 0, (key, path)
        print("Smoke test passed.")
    finally:
        shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    main()
