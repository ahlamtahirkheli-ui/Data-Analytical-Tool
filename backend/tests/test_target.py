import numpy as np
import pandas as pd
import pytest

from analysis import AnalysisError, EU27
from target_markets import classify_countries, classify_demographics, recommendation


def make_df(levels, growths=None, year=2020, start=2014, geo_names=None):
    """Made-up countries: usage in `year` and (optionally) a growth since `start`."""
    rows = []
    for i, level in enumerate(levels):
        name = geo_names[i] if geo_names else f"C{i}"
        rows.append((name, year, level, False))
        if growths is not None and not np.isnan(growths[i]):
            rows.append((name, start, level - growths[i], False))
    rows.append((EU27, year, float(np.mean(levels)), True))
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


def mobile_df(levels, names=None):
    rows = [((names[i] if names else f"C{i}"), 2019, v, False) for i, v in enumerate(levels)]
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


LEVELS = [10, 12, 14, 30, 32, 34, 60, 62, 64]            # three clear thirds
GROWTH = [20, 5, np.nan, 10, 10, 10, 10, 10, 10]


def test_countries_split_into_lagging_middle_leading():
    m = classify_countries(make_df(LEVELS, GROWTH), mobile_df(LEVELS)).set_index("country")
    assert set(m.loc[["C0", "C1", "C2"], "tier"]) == {"Lagging"}
    assert set(m.loc[["C3", "C4", "C5"], "tier"]) == {"Middle"}
    assert set(m.loc[["C6", "C7", "C8"], "tier"]) == {"Leading"}


def test_lagging_segments_depend_on_growth():
    m = classify_countries(make_df(LEVELS, GROWTH), mobile_df(LEVELS)).set_index("country")
    assert m.loc["C0", "segment"].startswith("Emerging")          # growth 20 is above the median
    assert m.loc["C1", "segment"].startswith("Slower-growing")    # growth 5 is below
    assert m.loc["C2", "segment"] == "Lagging (no 2014 baseline)" # no 2014 value


def test_lagging_on_both_and_eu_flag():
    names = ["Serbia"] + [f"C{i}" for i in range(1, 9)]
    m = classify_countries(make_df(LEVELS, GROWTH, geo_names=names), mobile_df(LEVELS, names)).set_index("country")
    assert m.loc["Serbia", "lagging_on_both"] and not m.loc["Serbia", "eu_member"]
    assert m.loc["C1", "eu_member"]


def test_aggregates_are_never_classified():
    m = classify_countries(make_df(LEVELS, GROWTH), mobile_df(LEVELS))
    assert not m["country"].str.startswith("European Union").any()


def test_too_few_countries_is_rejected():
    with pytest.raises(AnalysisError):
        classify_countries(make_df([10, 20, 30]), mobile_df([10, 20, 30]))


def test_borderline_countries_are_flagged():
    levels = [10, 12, 29.5, 30, 30.4, 34, 60, 62, 64]            # C2 and C3 sit on the lagging cut-off
    growth = [40, 40, 40, 10, 10, 10, 10, 10, 10]
    m = classify_countries(make_df(levels, growth), mobile_df(levels)).set_index("country")
    assert m.loc["C2", "borderline"] and m.loc["C3", "borderline"]
    assert not m.loc["C0", "borderline"]


def test_demographic_segments():
    def grp(start, end):
        return pd.DataFrame([(EU27, 2014, start, True), (EU27, 2020, end, True)],
                            columns=["geo", "year", "value", "is_aggregate"])
    data = {"All individuals": grp(20, 35), "A": grp(10, 20), "B": grp(10, 30),     # low use: slow / fast
            "C": grp(40, 50), "D": grp(20, 60)}                                     # high use: slow / fast
    d = classify_demographics(data).set_index("group")
    assert "All individuals" not in d.index                      # benchmark is excluded
    assert d.loc["A", "segment"].startswith("Slower-growing")
    assert d.loc["B", "segment"].startswith("Emerging")


def test_recommendation_lists_are_consistent():
    m = classify_countries(make_df(LEVELS, GROWTH), mobile_df(LEVELS))
    d = pd.DataFrame({"group": ["X"], "usage": [10.0], "relative_growth_pct": [90.0],
                      "segment": ["Emerging segment (low use, fast growth)"], "borderline": [False]})
    rec = recommendation(m, d)
    assert set(rec["lagging_countries"]) == {"C0", "C1", "C2"}
    assert rec["emerging_groups"] == ["X"]


# --- real-data findings ---
def test_real_lagging_countries_include_the_four_without_a_2014_baseline():
    from analysis import load_clean
    m = classify_countries(load_clean(1), load_clean(23)).set_index("country")
    for country in ["Bosnia and Herzegovina", "Serbia", "T\u00fcrkiye", "Albania"]:
        assert m.loc[country, "tier"] == "Lagging"
        assert m.loc[country, "segment"] == "Lagging (no 2014 baseline)"
    assert m.loc["Bulgaria", "tier"] == "Lagging" and m.loc["Bulgaria", "eu_member"]


def test_real_oldest_groups_are_emerging():
    d = classify_demographics().set_index("group")
    assert d.loc["Age 55-64", "segment"].startswith("Emerging")
    assert d.loc["Age 45-54", "segment"].startswith("Emerging")