import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphalens import plotting, tears, utils


@pytest.mark.parametrize("as_frame", [False, True])
def test_raw_spread_plot_does_not_claim_unit_gross_or_rescale(as_frame):
    dates = pd.bdate_range("2025-01-06", periods=3)
    spread = pd.Series([0.006, -0.001, 0.005], index=dates, name="1D")
    _, ax = plt.subplots()
    try:
        plotting.plot_mean_quantile_returns_spread_time_series(
            spread.to_frame() if as_frame else spread, ax=[ax] if as_frame else ax
        )
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [60, -10, 50])
        labels = (ax.get_title(), ax.get_ylabel())
        assert all(labels)
        assert all("100% gross" not in label for label in labels), labels
    finally:
        plt.close("all")


def test_all_missing_spread_without_axes_draws_nothing():
    spread = pd.Series(np.nan, index=pd.bdate_range("2025-01-06", periods=3), name="1D")
    plot = plotting.plot_mean_quantile_returns_spread_time_series
    try:
        assert plot(spread) is None
        assert plot(spread.to_frame()) == [None]
    finally:
        plt.close("all")


def test_tear_sheet_leaves_spread_panel_without_observations_unlabelled(monkeypatch):
    dates = pd.bdate_range("2025-01-06", periods=5)
    prices = pd.DataFrame(
        100 * 1.01 ** np.arange(20).reshape(5, 4), index=dates, columns=list("abcd")
    )
    # The bottom and top bins never occur on the same date.
    factor = pd.Series(
        np.repeat([1.0, 2.0, 1.0, 2.0], 4),
        index=pd.MultiIndex.from_product(
            [dates[:4], prices.columns], names=["date", "asset"]
        ),
    )
    panel = utils.get_clean_factor_and_forward_returns(
        factor,
        prices,
        periods=(1,),
        quantiles=None,
        bins=[0.5, 1.5, 2.5],
        filter_zscore=None,
    )
    titles = []
    monkeypatch.setattr(
        plt, "show", lambda: titles.extend(a.get_title() for a in plt.gcf().axes)
    )
    try:
        tears.create_returns_tear_sheet(panel, long_short=True)
        assert titles
        assert not any("100% gross" in title for title in titles), titles
    finally:
        plt.close("all")


def test_returns_tear_sheet_labels_and_scales_spread_and_error_band_once(monkeypatch):
    dates = pd.bdate_range("2025-01-06", periods=5)
    rates = np.array([0.001, 0.003, 0.006, 0.010])
    prices = pd.DataFrame(
        100 * (1 + rates) ** np.arange(5)[:, None], index=dates, columns=list("abcd")
    )
    factor = pd.Series(
        np.tile([1.0, 2.0, 3.0, 4.0], 3),
        index=pd.MultiIndex.from_product(
            [dates[:3], prices.columns], names=["date", "asset"]
        ),
    )
    panel = utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=(1,), quantiles=2, filter_zscore=None
    )
    axes = []
    monkeypatch.setattr(plt, "show", lambda: axes.extend(plt.gcf().axes))
    try:
        tears.create_returns_tear_sheet(panel, long_short=True)
        (ax,) = [axis for axis in axes if "100% gross" in axis.get_title()]
        assert "1D Period" in ax.get_title()
        assert "100% gross" in ax.get_ylabel()
        # Leg means are 20 and 80 bps. Their standard errors are 10 and 20 bps.
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [30, 30, 30])
        vertices = ax.collections[0].get_paths()[0].vertices
        # Half-sized legs and a half-standard-error band give a 5.59017 bps radius.
        days = np.unique(vertices[:, 0])
        assert len(days) == 3
        for day in days:
            edges = vertices[vertices[:, 0] == day, 1]
            np.testing.assert_allclose(
                [edges.min(), edges.max()], [24.40983006, 35.59016994]
            )
    finally:
        plt.close("all")
