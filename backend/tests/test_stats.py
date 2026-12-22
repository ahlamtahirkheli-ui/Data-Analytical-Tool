import pandas as pd
import pytest

from analysis import AnalysisError
from stats_analysis import (age_group_tests, convergence, growth_outliers, growth_significance,
                            normality_by_year, trend_test)


def make_df(increases, start=10.0):
    """Made-up countries whose 2014->2020 increases are known."""
    rows = []
    for i, inc in enumerate(increases):
        rows += [(f"C{i}", 2014, start + i, False), (f"C{i}", 2020, start + i + inc, False)]
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


def test_significance_detects_a_clear_rise():
    res = growth_significance(make_df([10, 11, 12, 13, 14, 15, 16, 17]))
    assert res["mean_increase"] == 13.5
    assert res["t_p"] < 0.001
    assert res["ci95"][0] < 13.5 < res["ci95"][1]


def test_significance_needs_enough_countries():
    with pytest.raises(AnalysisError):
        growth_significance(make_df([5, 6, 7]))


def test_outlier_is_flagged():
    res = growth_outliers(make_df([10, 11, 12, 13, 12, 11, 10, 60]))
    assert list(res["outliers"]["country"]) == ["C7"]


def test_no_outliers_in_even_data():
    assert growth_outliers(make_df([10, 11, 12, 13, 12, 11, 10, 12]))["outliers"].empty


def test_convergence_detects_catch_up():
    rows = []
    for i in range(10):                       # lower start -> bigger increase, perfectly
        rows += [(f"C{i}", 2014, 10 + 5 * i, False), (f"C{i}", 2020, 60, False)]
    df = pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])
    res = convergence(df)
    assert res["pearson_r"] == pytest.approx(-1.0)
    assert res["slope"] == pytest.approx(-1.0)


def test_trend_test_on_a_straight_line():
    rows = [("X", y, 10 + 3 * (y - 2014), False) for y in range(2014, 2021)]
    res = trend_test(pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"]), geo="X")
    assert res["slope_per_year"] == 3.0 and res["r_squared"] == 1.0


def test_normality_has_one_row_per_year():
    df = make_df([10, 11, 12, 13, 14, 15, 16, 17])
    assert list(normality_by_year(df)["year"]) == [2014, 2020]


# --- real-data findings ---
def test_real_age_groups_do_not_differ_significantly():
    res = age_group_tests(2019, 2020)
    assert res["n_countries"] > 30
    assert res["friedman_p"] > 0.05            # Q2 "winner" is not statistically distinct


def test_real_growth_is_significant():
    from analysis import load_clean
    res = growth_significance(load_clean(1))
    assert res["t_p"] < 0.001 and res["n_countries"] == 30