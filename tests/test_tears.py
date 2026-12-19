#
# Copyright 2017 Quantopian, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings

from unittest import TestCase
from unittest.mock import patch, Mock
from parameterized import parameterized
from numpy import nan
from numpy.testing import assert_allclose
from pandas import DataFrame, MultiIndex, Series, date_range, Timedelta, concat

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from alphalens.tears import (  # noqa: E402
    create_returns_tear_sheet,
    create_information_tear_sheet,
    create_turnover_tear_sheet,
    create_summary_tear_sheet,
    create_full_tear_sheet,
    create_event_returns_tear_sheet,
    create_event_study_tear_sheet,
)  # noqa: E402

from alphalens.utils import (  # noqa: E402
    get_clean_factor,
    get_clean_factor_and_forward_returns,
)
from alphalens.plotting import plot_turnover_table  # noqa: E402


@patch("matplotlib.pyplot.show", Mock())
class TearsTestCase(TestCase):
    tickers = ["A", "B", "C", "D", "E", "F"]

    factor_groups = {"A": 1, "B": 2, "C": 1, "D": 2, "E": 1, "F": 2}

    price_data = [
        [1.25**i, 1.50**i, 1.00**i, 0.50**i, 1.50**i, 1.00**i] for i in range(1, 51)
    ]

    factor_data = [
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, 4, 2, 1, nan, nan],
        [3, nan, nan, 1, 4, 2],
        [3, nan, nan, 1, 4, 2],
    ]

    event_data = [
        [1, nan, nan, nan, nan, nan],
        [4, nan, nan, 7, nan, nan],
        [nan, nan, nan, nan, nan, nan],
        [nan, 3, nan, 2, nan, nan],
        [1, nan, nan, nan, nan, nan],
        [nan, nan, 2, nan, nan, nan],
        [nan, nan, nan, 2, nan, nan],
        [nan, nan, nan, 1, nan, nan],
        [2, nan, nan, nan, nan, nan],
        [nan, nan, nan, nan, 5, nan],
        [nan, nan, nan, 2, nan, nan],
        [nan, nan, nan, nan, nan, nan],
        [2, nan, nan, nan, nan, nan],
        [nan, nan, nan, nan, nan, 5],
        [nan, nan, nan, 1, nan, nan],
        [nan, nan, nan, nan, 4, nan],
        [5, nan, nan, 4, nan, nan],
        [nan, nan, nan, 3, nan, nan],
        [nan, nan, nan, 4, nan, nan],
        [nan, nan, 2, nan, nan, nan],
        [5, nan, nan, nan, nan, nan],
        [nan, 1, nan, nan, nan, nan],
        [nan, nan, nan, nan, 4, nan],
        [0, nan, nan, nan, nan, nan],
        [nan, 5, nan, nan, nan, 4],
        [nan, nan, nan, nan, nan, nan],
        [nan, nan, 5, nan, nan, 3],
        [nan, nan, 1, 2, 3, nan],
        [nan, nan, nan, 5, nan, nan],
        [nan, nan, 1, nan, 3, nan],
    ]

    #
    # business days calendar
    #
    bprice_index = date_range(start="2015-1-10", end="2015-3-22", freq="B")
    bprice_index.name = "date"
    bprices = DataFrame(index=bprice_index, columns=tickers, data=price_data)

    bfactor_index = date_range(start="2015-1-15", end="2015-2-25", freq="B")
    bfactor_index.name = "date"
    bfactor = (
        DataFrame(index=bfactor_index, columns=tickers, data=factor_data)
        .stack()
        .dropna()
    )

    #
    # full calendar
    #
    price_index = date_range(start="2015-1-10", end="2015-2-28")
    price_index.name = "date"
    prices = DataFrame(index=price_index, columns=tickers, data=price_data)

    factor_index = date_range(start="2015-1-15", end="2015-2-13")
    factor_index.name = "date"
    factor = (
        DataFrame(index=factor_index, columns=tickers, data=factor_data)
        .stack()
        .dropna()
    )

    #
    # intraday factor
    #
    today_open = DataFrame(
        index=price_index + Timedelta("9h30m"),
        columns=tickers,
        data=price_data,
    )
    today_open_1h = DataFrame(
        index=price_index + Timedelta("10h30m"),
        columns=tickers,
        data=price_data,
    )
    today_open_1h += today_open_1h * 0.001
    today_open_3h = DataFrame(
        index=price_index + Timedelta("12h30m"),
        columns=tickers,
        data=price_data,
    )
    today_open_3h -= today_open_3h * 0.002
    intraday_prices = concat([today_open, today_open_1h, today_open_3h]).sort_index()

    intraday_factor = (
        DataFrame(
            index=factor_index + Timedelta("9h30m"),
            columns=tickers,
            data=factor_data,
        )
        .stack()
        .dropna()
    )

    #
    # event factor
    #
    bevent_factor = (
        DataFrame(index=bfactor_index, columns=tickers, data=event_data)
        .stack()
        .dropna()
    )

    event_factor = (
        DataFrame(index=factor_index, columns=tickers, data=event_data).stack().dropna()
    )

    all_prices = [prices, bprices]
    all_factors = [factor, bfactor]
    all_events = [event_factor, bevent_factor]

    def __localize_prices_and_factor(self, prices, factor, tz):
        if tz is not None:
            factor = factor.unstack()
            factor.index = factor.index.tz_localize(tz)
            factor = factor.stack().dropna()
            prices = prices.copy()
            prices.index = prices.index.tz_localize(tz)
        return prices, factor

    @parameterized.expand([(2, (1, 5, 10), None), (3, (2, 4, 6), 20)])
    def test_create_returns_tear_sheet(self, quantiles, periods, filter_zscore):
        """
        Test no exceptions are thrown
        """

        factor_data = get_clean_factor_and_forward_returns(
            self.factor,
            self.prices,
            quantiles=quantiles,
            periods=periods,
            filter_zscore=filter_zscore,
        )

        create_returns_tear_sheet(
            factor_data, long_short=False, group_neutral=False, by_group=False
        )

    @parameterized.expand([(1, (1, 5, 10), None), (4, (1, 2, 3, 7), 20)])
    def test_create_information_tear_sheet(self, quantiles, periods, filter_zscore):
        """
        Test no exceptions are thrown
        """
        factor_data = get_clean_factor_and_forward_returns(
            self.factor,
            self.prices,
            quantiles=quantiles,
            periods=periods,
            filter_zscore=filter_zscore,
        )

        create_information_tear_sheet(factor_data, group_neutral=False, by_group=False)

    @parameterized.expand(
        [
            (2, (2, 3, 6), None, 20),
            (4, (1, 2, 3, 7), None, None),
            (2, (2, 3, 6), ["1D", "2D"], 20),
            (4, (1, 2, 3, 7), ["1D"], None),
            (2, (1, 2), [], None),
        ]
    )
    def test_create_turnover_tear_sheet(
        self, quantiles, periods, turnover_periods, filter_zscore
    ):
        """
        Test no exceptions are thrown
        """
        factor_data = get_clean_factor_and_forward_returns(
            self.factor,
            self.prices,
            quantiles=quantiles,
            periods=periods,
            filter_zscore=filter_zscore,
        )

        create_turnover_tear_sheet(factor_data, turnover_periods)

    @parameterized.expand([(None,), (["1D", "2D"],)])
    def test_daily_turnover_retains_nonempty_horizons(self, turnover_periods):
        dates = self.factor.index.get_level_values("date").unique()[:6]
        factor_data = get_clean_factor_and_forward_returns(
            self.factor.loc[dates],
            self.prices,
            quantiles=2,
            periods=(1, 2),
            filter_zscore=None,
        )
        with patch(
            "alphalens.plotting.plot_turnover_table", wraps=plot_turnover_table
        ) as table:
            create_turnover_tear_sheet(factor_data, turnover_periods)

        turnover, autocorrelation = plot_turnover_table(
            *table.call_args.args, return_df=True
        )
        self.assertEqual(list(turnover.columns), ["1D", "2D"])
        self.assertEqual(list(autocorrelation.columns), ["1D", "2D"])
        assert_allclose(turnover, 0)
        assert_allclose(autocorrelation, 1)

    @parameterized.expand([(2, (1, 5, 10), None), (3, (1, 2, 3, 7), 20)])
    def test_create_summary_tear_sheet(self, quantiles, periods, filter_zscore):
        """
        Test no exceptions are thrown
        """
        factor_data = get_clean_factor_and_forward_returns(
            self.factor,
            self.prices,
            quantiles=quantiles,
            periods=periods,
            filter_zscore=filter_zscore,
        )

        create_summary_tear_sheet(factor_data, long_short=True, group_neutral=False)
        create_summary_tear_sheet(factor_data, long_short=False, group_neutral=False)

    @parameterized.expand(
        [
            (True, True, [-0.4, 0.4]),
            (True, False, [-0.4, 0.4]),
            (False, True, [0.6, 1.0]),
            (False, False, [0.6, 1.0]),
        ]
    )
    def test_summary_information_coefficient(self, group_neutral, long_short, expected):
        dates = date_range("2026-01-05", periods=4, freq="B")
        assets = ["A", "B", "C", "D"]
        index = MultiIndex.from_product([dates, assets], names=["date", "asset"])
        factor = Series([1.0, 2.0, 3.0, 4.0] * len(dates), index=index)
        returns = DataFrame(
            {
                "1D": [0.02, 0.01, 0.15, 0.11] * len(dates),
                "2D": [0.01, 0.02, 0.11, 0.15] * len(dates),
            },
            index=index,
        )
        factor_data = get_clean_factor(
            factor, returns, groupby={"A": "X", "B": "X", "C": "Y", "D": "Y"},
            quantiles=2,
        )

        for tear_sheet, options in (
            (create_summary_tear_sheet, {"long_short": long_short}),
            (create_information_tear_sheet, {}),
        ):
            with patch("alphalens.utils.display") as display:
                tear_sheet(factor_data, group_neutral=group_neutral, **options)
            tables = [
                call.args[0]
                for call in display.call_args_list
                if "IC Mean" in call.args[0].index
            ]
            self.assertEqual(len(tables), 1)
            # Raw return ranks are (2, 1, 4, 3) and (1, 2, 3, 4).
            # Subtracting each group's mean gives (3, 2, 4, 1) and (2, 3, 1, 4).
            assert_allclose(tables[0].loc["IC Mean", ["1D", "2D"]], expected)

    @parameterized.expand(
        [
            (2, (1, 5, 10), None, None),
            (3, (2, 4, 6), 20, "US/Eastern"),
            (4, (1, 8), 20, None),
            (4, (1, 2, 3, 7), None, "US/Eastern"),
        ]
    )
    def test_create_full_tear_sheet(self, quantiles, periods, filter_zscore, tz):
        """
        Test no exceptions are thrown
        """
        for factor, prices in zip(self.all_factors, self.all_prices):
            prices, factor = self.__localize_prices_and_factor(prices, factor, tz)
            factor_data = get_clean_factor_and_forward_returns(
                factor,
                prices,
                groupby=self.factor_groups,
                quantiles=quantiles,
                periods=periods,
                filter_zscore=filter_zscore,
            )

            create_full_tear_sheet(
                factor_data,
                long_short=False,
                group_neutral=False,
                by_group=False,
            )
            create_full_tear_sheet(
                factor_data,
                long_short=True,
                group_neutral=False,
                by_group=True,
            )
            create_full_tear_sheet(
                factor_data, long_short=True, group_neutral=True, by_group=True
            )

    @parameterized.expand(
        [
            (2, (1, 5, 10), None, None),
            (3, (2, 4, 6), 20, None),
            (4, (3, 4), None, "US/Eastern"),
            (1, (2, 3, 6, 9), 20, "US/Eastern"),
        ]
    )
    def test_create_event_returns_tear_sheet(
        self, quantiles, periods, filter_zscore, tz
    ):
        """
        Test no exceptions are thrown
        """
        for factor, prices in zip(self.all_factors, self.all_prices):
            prices, factor = self.__localize_prices_and_factor(prices, factor, tz)
            factor_data = get_clean_factor_and_forward_returns(
                factor,
                prices,
                groupby=self.factor_groups,
                quantiles=quantiles,
                periods=periods,
                filter_zscore=filter_zscore,
            )

            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=False,
                group_neutral=False,
                by_group=False,
            )
            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=True,
                group_neutral=False,
                by_group=False,
            )
            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=False,
                group_neutral=True,
                by_group=False,
            )
            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=False,
                group_neutral=False,
                by_group=True,
            )
            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=True,
                group_neutral=False,
                by_group=True,
            )
            create_event_returns_tear_sheet(
                factor_data,
                prices,
                avgretplot=(5, 11),
                long_short=False,
                group_neutral=True,
                by_group=True,
            )

    @parameterized.expand(
        [
            ((6, 8), None, None),
            ((6, 8), None, None),
            ((6, 3), 20, None),
            # ((6, 3), 20, 'US/Eastern'), # TODO: these tests fail
            ((0, 3), None, None),
            # ((3, 0), 20, 'US/Eastern') # TODO: these tests fail
        ]
    )
    def test_create_event_study_tear_sheet(self, avgretplot, filter_zscore, tz):
        """
        Test no exceptions are thrown
        """
        for factor, prices in zip(self.all_events, self.all_prices):
            prices, factor = self.__localize_prices_and_factor(prices, factor, tz)
            factor_data = get_clean_factor_and_forward_returns(
                factor,
                prices,
                bins=1,
                quantiles=None,
                periods=(1, 2),
                filter_zscore=filter_zscore,
            )

            create_event_study_tear_sheet(factor_data, prices, avgretplot=avgretplot)
