"""HRP with degenerate inputs (src/analytics/hrp.py).

A flat-price (zero-variance) asset, an all-NaN column, or two assets whose
histories never overlap leaves correlations undefined. HRP must still return
finite, non-negative weights that sum to 1 instead of raising
"Distance matrix must be symmetric".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.hrp import hrp_weights


@pytest.fixture
def base() -> pd.DataFrame:
    idx = pd.bdate_range("2022-01-03", periods=300)
    rng = np.random.default_rng(3)
    return pd.DataFrame(rng.normal(0, 0.01, (300, 4)), index=idx, columns=list("ABCD"))


def _assert_valid(w: pd.Series, columns) -> None:
    assert list(w.index) == list(columns)
    assert np.isfinite(w.values).all()
    assert (w.values >= 0).all()
    assert w.sum() == pytest.approx(1.0)


def test_flat_price_asset(base):
    df = base.assign(FLAT=0.0)
    w = hrp_weights(df)
    _assert_valid(w, df.columns)
    # A riskless asset takes the whole allocation in inverse-variance splits.
    assert w["FLAT"] == pytest.approx(1.0)


def test_flat_price_asset_in_first_column(base):
    df = base.assign(FLAT=0.0)[["FLAT", "A", "B", "C", "D"]]
    w = hrp_weights(df)
    _assert_valid(w, df.columns)
    assert w["FLAT"] == pytest.approx(1.0)


def test_two_flat_assets_split_between_them(base):
    df = base.assign(F1=0.0, F2=0.0)
    w = hrp_weights(df)
    _assert_valid(w, df.columns)
    assert w[["F1", "F2"]].sum() == pytest.approx(1.0)
    assert w["F1"] == pytest.approx(w["F2"])


def test_all_nan_column(base):
    df = base.assign(EMPTY=np.nan)
    _assert_valid(hrp_weights(df), df.columns)


def test_assets_without_overlapping_history():
    idx = pd.bdate_range("2022-01-03", periods=60)
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(0, 0.01, (60, 4)), index=idx, columns=list("ABCD"))
    df.loc[idx[:30], "C"] = np.nan
    df.loc[idx[30:], "D"] = np.nan
    _assert_valid(hrp_weights(df), df.columns)


def test_all_assets_flat():
    idx = pd.bdate_range("2022-01-03", periods=50)
    df = pd.DataFrame(0.0, index=idx, columns=list("ABC"))
    _assert_valid(hrp_weights(df), df.columns)


def test_regular_inputs_unchanged(base):
    w = hrp_weights(base)
    _assert_valid(w, base.columns)
    # Pinned values from the implementation before the degenerate-input fix.
    expected = {"A": 0.246254, "B": 0.231136, "C": 0.260452, "D": 0.262158}
    for k, v in expected.items():
        assert w[k] == pytest.approx(v, abs=1e-6)
