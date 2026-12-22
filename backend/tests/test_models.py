import pandas as pd
import pytest

from analysis import AnalysisError, load_clean
from model_comparison import evaluate_models, forecast


def trend_df():
    """Two made-up countries with perfectly straight trends."""
    rows = []
    for year in range(2014, 2021):
        rows.append(("Aland", year, 10 + 5 * (year - 2014), False))    # +5 per year
        rows.append(("Bland", year, 20 + 2 * (year - 2014), False))    # +2 per year
    rows.append(("European Union - 27 countries (from 2020)", 2014, 99.0, True))
    return pd.DataFrame(rows, columns=["geo", "year", "value", "is_aggregate"])


def test_linear_model_is_exact_on_straight_trends():
    result = evaluate_models(trend_df())
    linear = result["table"].set_index("key").loc["linear"]
    assert linear["MAE"] == pytest.approx(0.0, abs=0.01)


def test_forecast_follows_the_trend():
    out = forecast(trend_df(), "linear", 2023).set_index("geo")
    assert out.loc["Aland", "predicted"] == pytest.approx(55.0)   # 10 + 5*9
    assert out.loc["Bland", "predicted"] == pytest.approx(38.0)   # 20 + 2*9
    assert out["rank"].idxmin() == "Aland"


def test_forecast_never_exceeds_100_percent():
    df = trend_df()
    df.loc[df["geo"] == "Aland", "value"] = df.loc[df["geo"] == "Aland", "year"].sub(2014).mul(20).add(10)
    out = forecast(df, "linear", 2023).set_index("geo")
    assert out.loc["Aland", "predicted"] == 100.0
    assert out.loc["Aland", "raw_prediction"] > 100


def test_aggregates_are_not_ranked():
    out = forecast(trend_df(), "linear", 2023)
    assert not out["geo"].str.startswith("European Union").any()


def test_unknown_model_rejected():
    with pytest.raises(AnalysisError):
        forecast(trend_df(), "magic", 2023)


def test_real_data_linear_beats_forest_on_holdout():
    result = evaluate_models(load_clean(1))
    assert result["best"] == "linear"
    assert result["table"].iloc[0]["RMSE"] < result["table"].iloc[1]["RMSE"]