import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphalens import tears, utils


def _clean(periods):
    dates = pd.bdate_range("2024-01-01", periods=40)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        (1 + rng.normal(0, 0.01, (40, 8))).cumprod(axis=0),
        index=dates,
        columns=list("ABCDEFGH"),
    )
    factor = pd.DataFrame(
        rng.normal(size=(30, 8)), index=dates[:30], columns=prices.columns
    ).stack()
    factor.index.names = ["date", "asset"]
    return utils.get_clean_factor_and_forward_returns(
        factor, prices, periods=periods, quantiles=4
    )


def _printed_tables(monkeypatch, tear_sheet, factor_data):
    printed = []
    with monkeypatch.context() as patch:
        patch.setattr(
            utils, "print_table", lambda table, *args, **kwargs: printed.append(table)
        )
        try:
            tear_sheet(factor_data)
        finally:
            plt.close("all")
    return printed


@pytest.mark.parametrize(
    "tear_sheet",
    [
        tears.create_summary_tear_sheet,
        tears.create_returns_tear_sheet,
        tears.create_turnover_tear_sheet,
        tears.create_full_tear_sheet,
    ],
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_repeated_periods_report_the_same_tables_as_unique_periods(
    tear_sheet, monkeypatch
):
    repeated = _clean((1, 1, 5))
    assert list(repeated.columns).count("1D") == 2
    original = repeated.copy()

    actual = _printed_tables(monkeypatch, tear_sheet, repeated)
    expected = _printed_tables(monkeypatch, tear_sheet, _clean((1, 5)))

    assert len(actual) == len(expected) > 0
    for left, right in zip(actual, expected):
        pd.testing.assert_frame_equal(left, right)
    pd.testing.assert_frame_equal(repeated, original)
