"""Transaction-cost accounting in the backtest engine (src/analytics/backtest.py).

Costs are charged on the dollars actually traded. Because trades are sized on
the portfolio value after costs, the reported total cost must equal the cost
rate times the traded value in the trade log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.backtest import build_backtest


@pytest.fixture
def prices() -> pd.DataFrame:
    idx = pd.bdate_range("2021-01-04", "2023-12-29")
    rng = np.random.default_rng(1)
    px = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + rng.normal(0.0008, 0.015, len(idx))),
            "B": 100 * np.cumprod(1 + rng.normal(0.0001, 0.004, len(idx))),
            "C": 50 * np.cumprod(1 + rng.normal(0.0003, 0.010, len(idx))),
        },
        index=idx,
    )
    return px


WEIGHTS = {"A": 0.5, "B": 0.3, "C": 0.2}


def test_opening_purchase_cost_is_charged_on_amount_invested():
    idx = pd.bdate_range("2022-01-03", periods=30)
    px = pd.DataFrame({"A": np.full(len(idx), 100.0), "B": np.full(len(idx), 50.0)}, index=idx)
    capital, bps = 100_000.0, 100.0  # 1%
    bt = build_backtest(px, {"A": 0.6, "B": 0.4}, capital, cost_bps=bps)
    rate = bps / 1e4
    # Flat prices: the only trade is the opening purchase of capital / (1 + rate).
    invested = capital / (1 + rate)
    assert bt.total_costs == pytest.approx(rate * invested, rel=1e-10)
    assert bt.values.iloc[0] == pytest.approx(invested, rel=1e-10)
    assert float(bt.trades["Value"].abs().sum()) == pytest.approx(invested, rel=1e-10)


@pytest.mark.parametrize("bps", [5, 10, 50, 100])
@pytest.mark.parametrize("freq", ["none", "monthly", "quarterly"])
def test_total_cost_matches_trade_log(prices, bps, freq):
    bt = build_backtest(prices, WEIGHTS, 100_000, rebalance_frequency=freq, cost_bps=bps)
    traded = float(bt.trades["Value"].abs().sum())
    assert bt.total_costs == pytest.approx(traded * bps / 1e4, rel=1e-9)


@pytest.mark.parametrize("mode", ["rescale", "cash"])
def test_total_cost_matches_trade_log_with_late_inception(prices, mode):
    px = prices.copy()
    px.loc[px.index[:200], "C"] = np.nan
    bt = build_backtest(px, WEIGHTS, 100_000, rebalance_frequency="quarterly",
                        cost_bps=25, inception_mode=mode)
    traded = float(bt.trades["Value"].abs().sum())
    assert bt.total_costs == pytest.approx(traded * 25 / 1e4, rel=1e-9)


def test_post_trade_weights_match_targets(prices):
    bt = build_backtest(prices, WEIGHTS, 100_000, rebalance_frequency="quarterly", cost_bps=50)
    wh = bt.weight_history
    for d in bt.rebalance_dates:
        for t, w in WEIGHTS.items():
            assert wh.loc[d, t] == pytest.approx(w, abs=1e-9)


def test_costs_reduce_terminal_value_monotonically(prices):
    finals = [
        build_backtest(prices, WEIGHTS, 100_000, rebalance_frequency="quarterly",
                       cost_bps=bps).values.iloc[-1]
        for bps in (0, 10, 50)
    ]
    assert finals[0] > finals[1] > finals[2]


def test_zero_cost_reports_zero(prices):
    bt = build_backtest(prices, WEIGHTS, 100_000, rebalance_frequency="monthly", cost_bps=0)
    assert bt.total_costs == 0.0
    assert bt.values.iloc[0] == pytest.approx(100_000)
