"""Periodic rebalancing schedule and turnover (src/analytics/rebalance.py).

Calendar period ends often fall on a weekend or holiday (e.g. Sunday
2024-03-31). The rebalanced series and the turnover table must still rebalance
on the last trading day of those periods, and each turnover figure must be the
trade made at that rebalance, measured since the previous one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.rebalance import (
    compute_turnover,
    drift_from_target,
    rebalanced_backtest,
)

WEIGHTS = {"A": 0.6, "B": 0.3, "C": 0.1}
RULES = {"monthly": "ME", "quarterly": "QE", "annual": "YE"}


@pytest.fixture
def prices() -> pd.DataFrame:
    idx = pd.bdate_range("2021-01-04", "2023-12-29")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + rng.normal(0.0008, 0.015, len(idx))),
            "B": 100 * np.cumprod(1 + rng.normal(0.0001, 0.004, len(idx))),
            "C": 50 * np.cumprod(1 + rng.normal(0.0004, 0.010, len(idx))),
        },
        index=idx,
    )


def _reference(prices: pd.DataFrame, weights: dict, capital: float, freq: str):
    """Independent loop: track holdings, rebalance on each period's last trading day."""
    cols = list(weights)
    px = prices[cols]
    w = np.array([weights[c] for c in cols])
    periods = px.index.to_period({"ME": "M", "QE": "Q", "YE": "Y"}[RULES[freq]])
    last_of_period = set()
    for i in range(len(px) - 1):
        if periods[i] != periods[i + 1]:
            last_of_period.add(px.index[i])
    last_of_period.add(px.index[-1])  # final period ends on the last observation

    shares = capital * w / px.iloc[0].values
    values, turnover = [], []
    for i, (dt, row) in enumerate(px.iterrows()):
        vals = shares * row.values
        pv = float(vals.sum())
        if i > 0 and dt in last_of_period:
            turnover.append((dt, float(np.abs(vals / pv - w).sum())))
            shares = pv * w / row.values
        values.append(pv)
    return pd.Series(values, index=px.index), turnover


def test_fixture_has_weekend_period_ends(prices):
    quarter_ends = pd.Series(1, index=prices.index).resample("QE").last().index
    assert any(d not in prices.index for d in quarter_ends)


@pytest.mark.parametrize("freq", ["monthly", "quarterly", "annual"])
def test_rebalanced_backtest_rebalances_every_period(prices, freq):
    ref, _ = _reference(prices, WEIGHTS, 100_000, freq)
    got = rebalanced_backtest(prices, WEIGHTS, 100_000, frequency=freq)
    pd.testing.assert_series_equal(got, ref, check_names=False, rtol=1e-12)


def test_quarterly_series_differs_from_buy_and_hold(prices):
    rebalanced = rebalanced_backtest(prices, WEIGHTS, 100_000, "quarterly")
    cols = list(WEIGHTS)
    w = np.array(list(WEIGHTS.values()))
    buy_hold = (prices[cols] * (100_000 * w / prices[cols].iloc[0].values)).sum(axis=1)
    assert len(rebalanced) == len(prices)
    assert rebalanced.iloc[0] == pytest.approx(100_000)
    assert not np.allclose(rebalanced.values, buy_hold.values)


@pytest.mark.parametrize("freq", ["monthly", "quarterly", "annual"])
def test_turnover_is_trade_since_previous_rebalance(prices, freq):
    _, expected = _reference(prices, WEIGHTS, 100_000, freq)
    drift = drift_from_target(prices, WEIGHTS, prices.index[0])
    table = compute_turnover(drift, frequency=freq)
    assert list(table["Date"]) == [d for d, _ in expected]
    np.testing.assert_allclose(table["Turnover"].values, [t for _, t in expected], rtol=1e-10)


def test_turnover_first_rebalance_equals_drift_from_start(prices):
    drift = drift_from_target(prices, WEIGHTS, prices.index[0])
    table = compute_turnover(drift, "quarterly")
    first = table["Date"].iloc[0]
    target = drift.iloc[0]
    assert table["Turnover"].iloc[0] == pytest.approx(float((drift.loc[first] - target).abs().sum()))


def test_turnover_zero_when_assets_move_together():
    idx = pd.bdate_range("2022-01-03", "2022-12-30")
    path = 100 * np.cumprod(np.full(len(idx), 1.001))
    px = pd.DataFrame({"A": path, "B": 2 * path}, index=idx)
    table = compute_turnover(drift_from_target(px, {"A": 0.5, "B": 0.5}, idx[0]), "quarterly")
    assert len(table) == 4
    np.testing.assert_allclose(table["Turnover"].values, 0.0, atol=1e-12)


def test_turnover_empty_input():
    out = compute_turnover(pd.DataFrame(), "quarterly")
    assert out.empty and list(out.columns) == ["Date", "Turnover"]
