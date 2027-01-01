import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from alphalens import performance, plotting, utils


class _UnitScaleNormal(type(stats.norm)):
    """A normal generator whose fit keeps a usable scale for constant data."""

    def fit(self, data, *args, **kwargs):
        return float(np.mean(data)), 1.0


def _factor_panel(factor, returns):
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=len(returns) // 4), list("ABCD")],
        names=["date", "asset"],
    )
    return pd.DataFrame({"factor": factor, "1D": np.array(returns) / 100}, index=index)


@pytest.mark.parametrize("return_df", [True, False])
def test_repeated_periods_keep_scalar_statistics_and_print(return_df, monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=4)
    returns = np.array([[0.01, 0.02, 0.03], [0.01, 0.03, 0.02], [0.01, 0.02, 0.03]])
    prices = pd.DataFrame(
        np.vstack([np.ones(3), (1 + returns).cumprod(axis=0)]),
        index=dates,
        columns=list("ABC"),
    )
    factor = pd.DataFrame(
        [[1, 2, 3]] * 3, index=dates[:-1], columns=prices.columns
    ).stack()
    factor.index.names = ["date", "asset"]
    clean = utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=(1, 1), quantiles=1
    )
    ic = performance.factor_information_coefficient(clean)
    assert list(ic.columns).count("1D") >= 2

    printed = []
    monkeypatch.setattr(utils, "print_table", printed.append)

    table = plotting.plot_information_table(ic, return_df=return_df)

    if return_df:
        pd.testing.assert_index_equal(table.index, ic.columns)
        assert table.dtypes.map(pd.api.types.is_numeric_dtype).all(), table.dtypes
        np.testing.assert_allclose(table["t-stat(IC)"], 5.0)
    else:
        # The printed layout has one column per horizon.
        assert table is None
        pd.testing.assert_index_equal(printed[0].columns, ic.columns)
        np.testing.assert_allclose(printed[0].loc["t-stat(IC)"].astype(float), 5.0)


def test_repeated_labels_keep_each_columns_own_statistics():
    ic = pd.DataFrame(
        [[0.1, -0.4], [0.2, -0.1], [0.6, np.nan], [0.3, -0.2]],
        index=pd.bdate_range("2024-01-01", periods=4),
        columns=["1D", "1D"],
    )

    table = plotting.plot_information_table(ic, return_df=True)

    for row, observed in enumerate([[0.1, 0.2, 0.6, 0.3], [-0.4, -0.1, -0.2]]):
        test = stats.ttest_1samp(observed, 0)
        np.testing.assert_allclose(
            table.iloc[row][["IC Mean", "t-stat(IC)", "IC Skew", "IC Kurtosis"]],
            [
                np.mean(observed),
                test.statistic,
                stats.skew(observed),
                stats.kurtosis(observed),
            ],
        )


def test_series_keeps_mean_standard_deviation_and_risk_adjusted_ic():
    data = _factor_panel(
        [1, 2, 3, 4] * 3 + [1, 1, 1, 1],
        [2, 4, 1, 3, 3, 1, 4, 2, 4, 1, 2, 3, 1, 2, 3, 4],
    )
    ic = performance.factor_information_coefficient(data)
    np.testing.assert_allclose(ic["1D"], [0, 0, -0.2, np.nan], atol=1e-14)

    table = plotting.plot_information_table(ic["1D"], return_df=True)

    np.testing.assert_allclose(
        table.loc["1D", ["IC Mean", "IC Std.", "Risk-Adjusted IC", "t-stat(IC)"]],
        [-1 / 15, 0.2 / np.sqrt(3), -1 / np.sqrt(3), -1],
    )


@pytest.mark.parametrize("count", [2, 1, 0])
def test_qq_labels_and_explains_horizon_without_normal_fit(count):
    data = _factor_panel(
        [1, 2, 3, 4] * count + [1, 1, 1, 1] * (3 - count), [1, 2, 3, 4] * 3
    )
    ic = performance.factor_information_coefficient(data)
    np.testing.assert_allclose(ic["1D"], [1.0] * count + [np.nan] * (3 - count))
    _, ax = plt.subplots()
    try:
        plotting.plot_ic_qq(ic, ax=[ax])
        assert "1D" in ax.get_title()
        note = " ".join(text.get_text() for text in ax.texts)
        assert ("n=%d" % count if count else "No IC observations") in note
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "values, dist",
    [
        ([0.4, 0.4], stats.t),
        ([0.2, 0.2000000000005], stats.norm),
        ([0.2, 0.2], _UnitScaleNormal()),
    ],
)
def test_qq_still_plots_samples_that_have_a_fit(values, dist):
    ic = pd.DataFrame(
        {"1D": values}, index=pd.bdate_range("2024-01-01", periods=len(values))
    )
    _, ax = plt.subplots()
    try:
        plotting.plot_ic_qq(ic, theoretical_dist=dist, ax=[ax])
        points = ax.lines[0].get_xydata()
        assert len(points) == len(values)
        assert np.isfinite(points).all(), points
        assert not ax.texts
    finally:
        plt.close("all")


def test_empty_ic_histogram_keeps_horizon_label():
    ic = pd.DataFrame(
        {"1D": [np.nan] * 3}, index=pd.bdate_range("2024-01-01", periods=3)
    )
    _, ax = plt.subplots()
    try:
        plotting.plot_ic_hist(ic, ax=[ax])
        assert "1D" in ax.get_title()
    finally:
        plt.close("all")
