import shutil

import pandas as pd
import pytest

from analysis import AnalysisError, load_clean
from r_bridge import compare_python_and_r, find_rscript, forecast_with_r, run_r_script


def r_available():
    try:
        find_rscript()
        return True
    except AnalysisError:
        return False


needs_r = pytest.mark.skipif(not r_available(), reason="R is not installed")


def tiny_df():
    rows = []
    for year in (2014, 2018, 2019):
        rows.append(("Aland", year, 10 + 5 * (year - 2014), False))
        rows.append(("Bland", year, 20 + 2 * (year - 2014), False))
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


@needs_r
def test_r_forecast_gives_expected_values():
    out = forecast_with_r(tiny_df(), 2023).set_index("geo")
    assert out.loc["Aland", "predicted_r"] == pytest.approx(55.0)
    assert out.loc["Bland", "predicted_r"] == pytest.approx(38.0)


@needs_r
def test_python_and_r_agree_on_real_data():
    result = compare_python_and_r(load_clean(23), 2023)
    assert result["countries_compared"] > 30
    assert result["max_difference"] < 0.01      # only rounding differences


@needs_r
def test_r_failure_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("country,when,amount\nX,2014,1\n")
    with pytest.raises(AnalysisError):
        run_r_script(str(bad), str(tmp_path / "out.csv"), 2023)