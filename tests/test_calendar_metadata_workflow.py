import numpy as np
import pandas as pd
import pytest
from pandas.tseries.offsets import CustomBusinessDay

from alphalens import performance, utils


def _holiday_inputs(clock, timezone):
    holidays = pd.DatetimeIndex(
        ["2017-01-13", "2017-01-18", "2017-01-30", "2017-02-07"], tz=timezone
    )
    dates = pd.bdate_range("2017-01-12", "2017-02-15", tz=timezone).drop(holidays)
    dates = dates + pd.Timedelta(clock)
    prices = pd.DataFrame(
        100 * np.array([1.1, 0.9])[None, :] ** np.arange(len(dates))[:, None],
        index=dates,
        columns=["a", "b"],
    )
    factor = pd.Series(
        np.tile([1.0, 2.0], len(dates) - 3),
        index=pd.MultiIndex.from_product(
            [dates[:-3], ["a", "b"]], names=["date", "asset"]
        ),
    )
    return factor, prices, holidays


@pytest.mark.parametrize(
    "timezone, clock, holiday",
    [
        ("Asia/Tokyo", "0h", False),
        ("Australia/Brisbane", "0h", False),
        ("Australia/Brisbane", "9h", True),
        ("UTC", "0h", False),
        ("America/New_York", "0h", False),
        (None, "0h", False),
    ],
)
def test_daily_forward_horizons_follow_local_trading_dates(timezone, clock, holiday):
    """Keep Friday's next two trading-session returns distinct."""
    dates = pd.bdate_range("2026-01-09", periods=8 if holiday else 7, tz=timezone)
    if holiday:
        dates = dates.delete(1)
    dates = dates + pd.Timedelta(clock)
    assets = list("ABCD")
    prices = pd.DataFrame(
        [
            [100] * 4,
            [99, 102, 103, 110],
            [101, 98, 120, 105],
            [105] * 4,
            [115] * 4,
            [120] * 4,
            [125] * 4,
        ],
        index=dates,
        columns=assets,
    )
    factor = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.MultiIndex.from_product(
            [dates[:1], assets], names=["date", "asset"]
        ),
    )
    original_factor, original_prices = factor.copy(deep=True), prices.copy(deep=True)
    for periods in [(1,), (2,), (1, 2)]:
        columns = [f"{period}D" for period in periods]
        expected = prices.iloc[list(periods)].to_numpy().T / 100 - 1
        forward = utils.compute_forward_returns(factor, prices, periods=periods)
        panel = utils.get_clean_factor_and_forward_returns(
            factor, prices, periods=periods, quantiles=2, filter_zscore=None, max_loss=0
        )
        assert list(forward.columns) == columns
        assert list(utils.get_forward_returns_columns(panel.columns)) == columns
        pd.testing.assert_index_equal(forward.index, factor.index)
        pd.testing.assert_index_equal(panel.index, factor.index)
        np.testing.assert_allclose(forward.to_numpy(), expected)
        np.testing.assert_allclose(panel[columns].to_numpy(), expected)
        if 1 in periods:
            positions = performance.factor_positions(panel, "1D")
            assert positions.index[-1] == dates[1]
            np.testing.assert_array_equal(positions.iloc[-1], 0)
    pd.testing.assert_series_equal(factor, original_factor)
    pd.testing.assert_frame_equal(prices, original_prices)


@pytest.mark.parametrize("clock, period", [("22:00", 4), ("09:00", 18)])
def test_intraday_forward_horizons_keep_elapsed_hours(clock, period):
    """Daily-calendar handling must not add a day to a subday interval."""
    dates = pd.date_range(
        f"2026-01-05 {clock}", periods=40, freq="h", tz="Asia/Tokyo"
    )
    prices = pd.DataFrame(
        {"A": 100 + np.arange(len(dates)), "B": 100 - np.arange(len(dates))},
        index=dates,
    )
    factor = pd.Series(
        [1.0, 2.0],
        index=pd.MultiIndex.from_product(
            [dates[:1], prices.columns], names=["date", "asset"]
        ),
    )
    panel = utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=(period,), quantiles=2, filter_zscore=None
    )
    column = f"{period}h"
    assert list(utils.get_forward_returns_columns(panel.columns)) == [column]
    np.testing.assert_allclose(panel[column], [period / 100, -period / 100])


@pytest.mark.parametrize("clock", ["0h", "9h30min"])
@pytest.mark.parametrize("timezone", [None, "America/New_York"])
def test_cleaner_preserves_holiday_frequency_without_mutating_inputs(clock, timezone):
    factor, prices, holidays = _holiday_inputs(clock, timezone)
    original_factor, original_prices = factor.copy(deep=True), prices.copy(deep=True)
    original_frequency = factor.index.levels[0].freq
    forward = utils.compute_forward_returns(
        factor, prices, periods=(1, 2), filter_zscore=None
    )
    supplied = utils.get_clean_factor(factor, forward, quantiles=2)
    composed = utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=(1, 2), quantiles=2, filter_zscore=None
    )
    expected_holidays = tuple(np.datetime64(value.date()) for value in holidays)
    for panel in [forward, supplied, composed, composed.copy(deep=True)]:
        calendar = panel.index.levels[0].freq
        assert isinstance(calendar, CustomBusinessDay)
        assert calendar.weekmask == "Mon Tue Wed Thu Fri"
        assert calendar.holidays == expected_holidays
        pd.testing.assert_index_equal(panel.index, factor.index)
        np.testing.assert_allclose(panel["1D"], np.tile([0.1, -0.1], len(factor) // 2))
        np.testing.assert_allclose(
            panel["2D"], np.tile([0.21, -0.19], len(factor) // 2)
        )
    pd.testing.assert_frame_equal(supplied, composed)
    pd.testing.assert_series_equal(factor, original_factor)
    pd.testing.assert_frame_equal(prices, original_prices)
    assert factor.index.levels[0].freq == original_frequency


@pytest.mark.parametrize("clock", ["0h", "9h30min"])
@pytest.mark.parametrize("group_neutral", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_holiday_cleaner_positions_do_not_expire_on_closed_dates(
    clock, group_neutral, sparse
):
    factor, prices, holidays = _holiday_inputs(clock, None)
    missing_date = pd.Timestamp("2017-01-17") + pd.Timedelta(clock)
    if sparse:
        factor = factor.drop(index=missing_date, level="date")
    panel = utils.get_clean_factor_and_forward_returns(
        factor,
        prices,
        periods=(1,),
        quantiles=2,
        groupby={"a": "sector", "b": "sector"},
        filter_zscore=None,
    )
    positions = performance.factor_positions(panel, "1D", group_neutral=group_neutral)
    weights = performance.factor_weights(panel, group_adjust=group_neutral)
    pd.testing.assert_frame_equal(
        positions,
        performance.positions(weights, "1D", freq=panel.index.levels[0].freq),
    )
    assert not positions.index.normalize().isin(holidays).any()
    factor_dates = factor.index.get_level_values("date").unique()
    np.testing.assert_allclose(
        positions.loc[factor_dates], np.tile([-0.5, 0.5], (len(factor_dates), 1))
    )
    expiry = pd.Timestamp("2017-02-13") + pd.Timedelta(clock)
    if sparse:
        np.testing.assert_array_equal(positions.loc[missing_date], [0.0, 0.0])
    assert positions.index[-1] == expiry
    np.testing.assert_array_equal(positions.loc[expiry], [0.0, 0.0])
