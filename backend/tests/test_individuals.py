import pandas as pd
import pytest

from analysis import AnalysisError, EU27
from individuals_analysis import (age_gap, group_coverage, group_growth, group_profile)


def make_group(values: dict) -> pd.DataFrame:
    """values = {country: {year: value}}; adds an EU27 row (the average)."""
    rows = []
    for country, series in values.items():
        for year, v in series.items():
            rows.append((country, year, v, False))
    df = pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])
    eu = df.groupby("year")["value"].mean().reset_index()
    eu["geo"], eu["is_aggregate"] = EU27, True
    return pd.concat([df, eu], ignore_index=True)


def countries(start_vals, end_vals, years=(2014, 2020)):
    return {f"C{i}": {years[0]: s, years[1]: e} for i, (s, e) in enumerate(zip(start_vals, end_vals))}


def fake_data():
    s = [10, 12, 14, 16, 18, 20]
    return {
        "Young": make_group(countries([40 + x for x in s], [60 + x for x in s])),        # +20 each
        "Old": make_group(countries(s, [x + 5 for x in s])),                             # +5 each
        "OnlyStart": make_group({f"C{i}": {2014: 10 + i} for i in range(6)}),            # no 2020
    }


def test_growth_orders_groups_and_skips_incomplete_ones():
    res = group_growth(2014, 2020, data=fake_data())
    assert list(res["table"]["group"]) == ["Young", "Old"]
    assert res["table"].iloc[0]["mean_country_change"] == 20.0
    assert res["skipped"] == ["OnlyStart"]


def test_relative_growth_is_percent_of_start():
    row = group_growth(2014, 2020, data=fake_data())["table"].set_index("group").loc["Old"]
    assert row["eu27_relative_growth_pct"] == pytest.approx(100 * 5 / 15, abs=0.1)


def test_age_gap_widens_when_young_grow_faster():
    res = age_gap("Young", "Old", 2014, 2020, data=fake_data())
    assert res["gap_change"] == 15.0
    assert res["series"].iloc[-1]["gap_points"] > res["series"].iloc[0]["gap_points"]


def test_profile_falls_back_to_latest_year():
    data = {"G": make_group(countries([10, 20, 30], [15, 25, 35], years=(2014, 2019)))}
    row = group_profile(2020, data=data).iloc[0]
    assert row["year"] == 2019 and row["highest"] == "C2"


def test_coverage_reports_years_and_countries():
    row = group_coverage(fake_data()).set_index("group").loc["OnlyStart"]
    assert row["years_with_data"] == 1 and row["countries_in_latest_year"] == 6


def test_gap_needs_enough_countries():
    data = {"Young": make_group({"A": {2014: 5, 2020: 9}}), "Old": make_group({"A": {2014: 1, 2020: 2}})}
    with pytest.raises(AnalysisError):
        age_gap("Young", "Old", 2014, 2020, data=data)


# --- real-data findings ---
def test_real_ict_professionals_have_highest_use():
    assert group_profile(2020).iloc[0]["group"] == "ICT professionals"


def test_real_oldest_group_has_biggest_relative_growth():
    table = group_growth(2014, 2020)["table"].set_index("group")
    assert table["eu27_relative_growth_pct"].idxmax() == "Age 55-64"


def test_real_age_gap_widens_in_points_but_narrows_in_ratio():
    res = age_gap()
    assert res["gap_change"] > 0 and res["gap_change_p"] < 0.05
    assert res["ratio_change"] < 0 and res["ratio_change_p"] < 0.05