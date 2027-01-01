import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from alphalens import performance, plotting, utils


def test_constant_factor_day_does_not_poison_information_statistics_or_add_zero_ic():
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    returns = np.array(
        [
            [0.01, 0.02, 0.03],
            [0.01, 0.03, 0.02],
            [0.03, 0.02, 0.01],
            [0.01, 0.02, 0.03],
            [0.02, 0.01, 0.03],
        ]
    )
    prices = pd.DataFrame(
        np.vstack([np.ones(3), np.cumprod(1 + returns, axis=0)]),
        index=dates,
        columns=["A", "B", "C"],
    )
    factor = pd.DataFrame(
        [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 1, 1], [1, 2, 3]],
        index=dates[:-1],
        columns=prices.columns,
    ).stack()
    factor.index.names = ["date", "asset"]
    clean = utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=(1,), quantiles=1
    )
    ic = performance.factor_information_coefficient(clean)
    np.testing.assert_allclose(ic["1D"], [1, 0.5, -1, np.nan, 0.5], equal_nan=True)
    table = plotting.plot_information_table(ic, return_df=True)
    assert table.loc["1D", "t-stat(IC)"] == pytest.approx(1 / np.sqrt(3))
    assert np.isfinite(table.loc["1D", ["p-value(IC)", "IC Skew", "IC Kurtosis"]]).all()
    try:
        _, hist = plt.subplots()
        plotting.plot_ic_hist(ic, ax=[hist])
        assert sum(patch.get_height() for patch in hist.patches) == 4
        _, qq = plt.subplots()
        plotting.plot_ic_qq(ic, ax=[qq])
        assert len(qq.lines[0].get_xdata()) == 4
    finally:
        plt.close("all")


def test_each_horizon_keeps_its_own_missing_dates_and_true_zero():
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=5), list("ABCD")], names=["date", "asset"]
    )
    up, down, flat = [1, 2, 3, 4], [4, 3, 2, 1], [2, 4, 1, 3]
    missing = [np.nan] * 4
    data = pd.DataFrame(
        {
            "factor": up * 5,
            "1D": up + missing + flat + down + up,
            "5D": down + up + up + missing + up,
        },
        index=index,
    )
    ic = performance.factor_information_coefficient(data)
    np.testing.assert_allclose(ic["1D"], [1, np.nan, 0, -1, 1], atol=1e-14)
    np.testing.assert_allclose(ic["5D"], [-1, 1, 1, np.nan, 1], atol=1e-14)

    table = plotting.plot_information_table(ic, return_df=True)

    samples = [[1, 0, -1, 1], [-1, 1, 1, 1]]
    for horizon, observed in zip(["1D", "5D"], samples):
        expected = stats.ttest_1samp(observed, 0)
        np.testing.assert_allclose(
            table.loc[horizon],
            [
                np.mean(observed),
                np.std(observed, ddof=1),
                np.mean(observed) / np.std(observed, ddof=1),
                expected.statistic,
                expected.pvalue,
                stats.skew(observed),
                stats.kurtosis(observed),
            ],
            atol=1e-12,
        )

    try:
        _, hist = plt.subplots(1, 2)
        plotting.plot_ic_hist(ic, ax=hist)
        _, qq = plt.subplots(1, 2)
        plotting.plot_ic_qq(ic, ax=qq)
        for observed, hist_ax, qq_ax in zip(samples, hist, qq):
            bars = hist_ax.patches
            edges = [bar.get_x() for bar in bars]
            edges.append(edges[-1] + bars[-1].get_width())
            np.testing.assert_allclose(
                [edges[0], edges[-1]], [min(observed), max(observed)]
            )
            np.testing.assert_allclose(
                [bar.get_height() for bar in bars],
                np.histogram(observed, bins=edges)[0],
            )
            np.testing.assert_allclose(
                qq_ax.lines[0].get_ydata(),
                (np.sort(observed) - np.mean(observed)) / np.std(observed),
                atol=1e-12,
            )
    finally:
        plt.close("all")
