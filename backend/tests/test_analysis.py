import pandas as pd
import pytest

from analysis import AnalysisError, age_group_growth, country_growth, load_clean
from data_loader import DataLoadError, resolve_path


def make_df():
    """Tiny made-up dataset so the expected answer is known in advance."""
    rows = [
        ("Aland", 2014, 20.0, False), ("Aland", 2020, 45.0, False),   # +25
        ("Bland", 2014, 35.0, False), ("Bland", 2020, 55.0, False),   # +20
        ("Cland", 2014, 15.0, False), ("Cland", 2020, 43.0, False),   # +28
        ("Dland", 2014, None, False), ("Dland", 2020, 80.0, False),   # missing 2014
        ("European Union - 27 countries (from 2020)", 2014, 1.0, True),
        ("European Union - 27 countries (from 2020)", 2020, 99.0, True),
    ]
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


def test_country_growth_finds_largest_increase():
    result = country_growth(make_df(), 2014, 2020)
    assert result["winner"] == "Cland"
    assert result["increase"] == 28.0


def test_country_growth_excludes_missing_and_aggregates():
    result = country_growth(make_df(), 2014, 2020)
    assert result["excluded"] == [{"country": "Dland", "missing_years": [2014]}]
    assert "European Union - 27 countries (from 2020)" not in set(result["ranking"]["geo"])


def test_country_growth_rejects_unknown_year():
    with pytest.raises(AnalysisError):
        country_growth(make_df(), 1999, 2020)


def test_missing_cleaned_file_gives_clear_error(tmp_path):
    with pytest.raises(AnalysisError):
        load_clean(1, clean_dir=tmp_path)


def test_bad_path_is_rejected():
    with pytest.raises(DataLoadError):
        resolve_path("C:/this/does/not/exist.xlsx")


def test_unsupported_file_type_is_rejected(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(DataLoadError):
        resolve_path(str(bad))


# --- checks against the real Eurostat data (hand-calculated in Excel) ---
def test_real_q1_hungary():
    result = country_growth(load_clean(1), 2014, 2020)
    assert result["winner"] == "Hungary"
    assert result["increase"] == pytest.approx(44.57)


def test_real_q2_25_to_34_at_eu_level():
    result = age_group_growth(2019, 2020)
    assert result["winner"] == "25-34"
    assert result["table"].iloc[0]["eu27_increase"] == pytest.approx(4.71)